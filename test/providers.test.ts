import assert from 'node:assert/strict'
import test from 'node:test'
import { buildRequest, complete, EndpointError, parseCompletion, type CompletionRequest, type Endpoint } from '../src/providers.js'

const request: CompletionRequest = {
  messages: [{ role: 'system', content: 'Be brief.' }, { role: 'user', content: 'Name one colour.' }],
  maxTokens: 24,
  temperature: null,
  topLogprobs: null,
}
const openai: Endpoint = { api: 'openai', baseUrl: 'https://example.test/v1/', model: 'm', apiKey: 'sk-test' }
const anthropic: Endpoint = { api: 'anthropic', baseUrl: 'https://api.anthropic.com', model: 'claude', apiKey: 'ak-test' }

test('OpenAI-style requests send only what was asked', () => {
  const plain = buildRequest(openai, request)
  assert.equal(plain.url, 'https://example.test/v1/chat/completions')
  assert.equal(plain.headers.authorization, 'Bearer sk-test')
  assert.deepEqual(plain.body, { model: 'm', messages: request.messages, max_tokens: 24 })

  const greedy = buildRequest(openai, { ...request, temperature: 0, topLogprobs: 5 }, 'max_completion_tokens')
  assert.deepEqual(greedy.body, { model: 'm', messages: request.messages, max_completion_tokens: 24, temperature: 0, logprobs: true, top_logprobs: 5 })
  assert.equal(buildRequest({ ...openai, apiKey: null }, request).headers.authorization, undefined)
})

test('extra request fields are added without replacing the request itself', () => {
  const pinned = { provider: { only: ['anthropic'], allow_fallbacks: false }, model: 'another-model', messages: [] }
  const body = buildRequest({ ...openai, extraBody: pinned }, request).body
  assert.deepEqual(body.provider, pinned.provider)
  assert.equal(body.model, 'm')
  assert.deepEqual(body.messages, request.messages)
  assert.deepEqual(buildRequest({ ...anthropic, extraBody: { metadata: { user_id: 'u' } } }, request).body.metadata, { user_id: 'u' })
  assert.equal(parseCompletion('openai', { provider: 'Anthropic', choices: [{ message: { content: 'x' } }] }).provider, 'Anthropic')
})

test('Anthropic requests carry the system prompt apart and never ask for logprobs', () => {
  const http = buildRequest(anthropic, { ...request, temperature: 1, topLogprobs: 5 })
  assert.equal(http.url, 'https://api.anthropic.com/v1/messages')
  assert.equal(http.headers['x-api-key'], 'ak-test')
  assert.ok(http.headers['anthropic-version'])
  assert.deepEqual(http.body, { model: 'claude', max_tokens: 24, messages: [{ role: 'user', content: 'Name one colour.' }], system: 'Be brief.', temperature: 1 })
})

test('responses of both styles give the text and the stated model', () => {
  assert.deepEqual(
    parseCompletion('anthropic', { model: 'claude-x-20260101', content: [{ type: 'thinking', thinking: 'hm' }, { type: 'text', text: 'Blue' }], usage: { input_tokens: 14, output_tokens: 3 } }),
    { text: 'Blue', logprobs: null, reportedModel: 'claude-x-20260101', systemFingerprint: null, provider: null, promptTokens: 14 },
  )
  const parsed = parseCompletion('openai', {
    model: 'gpt-x-2026-01-01',
    system_fingerprint: 'fp_1',
    usage: { prompt_tokens: 25, completion_tokens: 1 },
    choices: [{ message: { content: 'Blue' }, logprobs: { content: [{ token: 'Blue', logprob: -0.1, top_logprobs: [{ token: 'Blue', logprob: -0.1 }] }] } }],
  })
  assert.equal(parsed.text, 'Blue')
  assert.equal(parsed.reportedModel, 'gpt-x-2026-01-01')
  assert.equal(parsed.systemFingerprint, 'fp_1')
  assert.equal(parsed.promptTokens, 25)
  assert.equal(parsed.logprobs!.tokens[0]!.token, 'Blue')
  assert.equal(parseCompletion('openai', { choices: [{ message: { content: null } }] }).text, '', 'a reasoning model out of tokens')
})

/** A fetch that answers with `responses` in turn and records the request bodies. */
function scripted(responses: readonly { status: number; body: unknown; headers?: Record<string, string> }[]) {
  const bodies: Record<string, unknown>[] = []
  let call = 0
  const fetchImpl = (async (_url: string | URL | Request, init?: RequestInit) => {
    bodies.push(JSON.parse(String(init?.body)))
    const response = responses[Math.min(call++, responses.length - 1)]!
    return new Response(typeof response.body === 'string' ? response.body : JSON.stringify(response.body), { status: response.status, headers: response.headers })
  }) as typeof fetch
  return { fetchImpl, bodies }
}

const ok = { status: 200, body: { model: 'm', choices: [{ message: { content: 'Blue' } }] } }
const noSleep = async () => {}

test('rate limits and server errors are retried; a refused request is not', async () => {
  const flaky = scripted([{ status: 429, body: 'slow down' }, { status: 503, body: 'busy' }, ok])
  assert.equal((await complete(openai, request, { fetchImpl: flaky.fetchImpl, sleep: noSleep })).text, 'Blue')
  assert.equal(flaky.bodies.length, 3)

  const refused = scripted([{ status: 400, body: { error: 'logprobs are not supported' } }, ok])
  await assert.rejects(complete(openai, request, { fetchImpl: refused.fetchImpl, sleep: noSleep }), (err: unknown) => err instanceof EndpointError && err.status === 400)
  assert.equal(refused.bodies.length, 1)

  const down = scripted([{ status: 500, body: 'down' }])
  await assert.rejects(complete(openai, request, { fetchImpl: down.fetchImpl, sleep: noSleep, attempts: 3 }), (err: unknown) => err instanceof EndpointError && err.status === 500)
  assert.equal(down.bodies.length, 3)
})

test('a model that wants max_completion_tokens gets it, from then on', async () => {
  const endpoint: Endpoint = { ...openai, model: 'newer-model' }
  const picky = scripted([{ status: 400, body: { error: { message: "Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead." } } }, ok])
  await complete(endpoint, request, { fetchImpl: picky.fetchImpl, sleep: noSleep })
  await complete(endpoint, request, { fetchImpl: picky.fetchImpl, sleep: noSleep })
  assert.deepEqual(picky.bodies.map(body => Object.keys(body).filter(key => key.startsWith('max_'))), [['max_tokens'], ['max_completion_tokens'], ['max_completion_tokens']])
})
