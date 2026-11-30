/**
 * Asking an endpoint for one completion: OpenAI-style chat completions (OpenAI, OpenRouter, vLLM,
 * llama.cpp, and most hosted or local servers) or Anthropic's Messages API.
 */
import { parseLogprobAnswer, type LogprobAnswer } from './logprobs.js'
import type { ProbeMessage } from './probes.js'

export type ApiKind = 'openai' | 'anthropic'

export interface Endpoint {
  api: ApiKind
  /** OpenAI-style: the URL ending in `/v1` (or wherever `chat/completions` lives). Anthropic: the origin. */
  baseUrl: string
  model: string
  apiKey: string | null
  /**
   * Fields added to every request body, for what an aggregator needs to serve one model one way: on
   * OpenRouter, `{"provider": {"only": ["<provider>"], "allow_fallbacks": false}}` pins the provider.
   * The tool's own fields (model, messages, token limit, temperature, logprobs) are not overridden.
   */
  extraBody?: Record<string, unknown>
}

export interface CompletionRequest {
  messages: readonly ProbeMessage[]
  maxTokens: number
  /** null: not sent, the endpoint's default applies (some models accept no other). */
  temperature: number | null
  /** Alternatives to ask for per token; null: no logprobs asked. */
  topLogprobs: number | null
}

export interface Completion {
  text: string
  /** null when none were asked for, or the endpoint returned none usable. */
  logprobs: LogprobAnswer | null
  /** The model name the response states (often more exact than the one asked for). */
  reportedModel: string | null
  systemFingerprint: string | null
  /** The upstream provider an aggregator says answered (OpenRouter's `provider`); null when not stated. */
  provider: string | null
  /**
   * Tokens of input the endpoint says it read (`usage.prompt_tokens`, Anthropic `usage.input_tokens`):
   * the request as the model saw it, with whatever system prompt and template the endpoint added.
   */
  promptTokens: number | null
}

/** The endpoint answered with an error status. */
export class EndpointError extends Error {
  readonly status: number
  readonly body: string

  constructor(status: number, body: string) {
    super(`endpoint answered ${status}: ${body.slice(0, 300)}`)
    this.name = 'EndpointError'
    this.status = status
    this.body = body
  }
}

type MaxTokensField = 'max_tokens' | 'max_completion_tokens'

export interface HttpRequest {
  url: string
  headers: Record<string, string>
  body: Record<string, unknown>
}

/** The HTTP request for `request` at `endpoint`. */
export function buildRequest(endpoint: Endpoint, request: CompletionRequest, maxTokensField: MaxTokensField = 'max_tokens'): HttpRequest {
  const base = endpoint.baseUrl.replace(/\/+$/, '')
  if (endpoint.api === 'anthropic') {
    const system = request.messages.filter(m => m.role === 'system').map(m => m.content).join('\n\n')
    return {
      url: `${base}/v1/messages`,
      headers: {
        'content-type': 'application/json',
        'anthropic-version': '2023-06-01',
        ...(endpoint.apiKey && { 'x-api-key': endpoint.apiKey }),
      },
      body: {
        ...endpoint.extraBody,
        model: endpoint.model,
        max_tokens: request.maxTokens,
        messages: request.messages.filter(m => m.role !== 'system'),
        ...(system !== '' && { system }),
        ...(request.temperature !== null && { temperature: request.temperature }),
      },
    }
  }
  return {
    url: `${base}/chat/completions`,
    headers: {
      'content-type': 'application/json',
      ...(endpoint.apiKey && { authorization: `Bearer ${endpoint.apiKey}` }),
    },
    body: {
      ...endpoint.extraBody,
      model: endpoint.model,
      messages: request.messages,
      [maxTokensField]: request.maxTokens,
      ...(request.temperature !== null && { temperature: request.temperature }),
      ...(request.topLogprobs !== null && { logprobs: true, top_logprobs: request.topLogprobs }),
    },
  }
}

function textOf(content: unknown): string {
  if (typeof content === 'string') return content
  if (!Array.isArray(content)) return ''
  return content
    .map(part => part && typeof part === 'object' && (part as Record<string, unknown>).type === 'text' ? (part as Record<string, unknown>).text : '')
    .filter(text => typeof text === 'string')
    .join('')
}

/** What a 2xx response body says. */
export function parseCompletion(api: ApiKind, json: unknown): Completion {
  const body = json && typeof json === 'object' ? json as Record<string, unknown> : {}
  const reportedModel = typeof body.model === 'string' ? body.model : null
  const usage = body.usage && typeof body.usage === 'object' ? body.usage as Record<string, unknown> : {}
  const read = api === 'anthropic' ? usage.input_tokens : usage.prompt_tokens
  const promptTokens = typeof read === 'number' && Number.isFinite(read) ? read : null
  if (api === 'anthropic') {
    return { text: textOf(body.content), logprobs: null, reportedModel, systemFingerprint: null, provider: null, promptTokens }
  }
  const choice = Array.isArray(body.choices) ? body.choices[0] as Record<string, unknown> | undefined : undefined
  const message = choice?.message as Record<string, unknown> | undefined
  return {
    text: textOf(message?.content),
    logprobs: parseLogprobAnswer(body),
    reportedModel,
    systemFingerprint: typeof body.system_fingerprint === 'string' ? body.system_fingerprint : null,
    provider: typeof body.provider === 'string' ? body.provider : null,
    promptTokens,
  }
}

export interface CompleteOptions {
  fetchImpl?: typeof fetch
  /** Tries per request, for 429, 5xx and network failures. */
  attempts?: number
  timeoutMs?: number
  /** Waits between tries (injected by tests). */
  sleep?: (ms: number) => Promise<void>
}

/** Endpoints that refused `max_tokens` and want `max_completion_tokens` (newer OpenAI models). */
const completionTokensEndpoints = new Set<string>()

const defaultSleep = (ms: number) => new Promise<void>(resolve => setTimeout(resolve, ms))

/** One completion from the endpoint; throws EndpointError for an error status once retries are spent. */
export async function complete(endpoint: Endpoint, request: CompletionRequest, options: CompleteOptions = {}): Promise<Completion> {
  const fetchImpl = options.fetchImpl ?? fetch
  const attempts = options.attempts ?? 4
  const sleep = options.sleep ?? defaultSleep
  const key = `${endpoint.baseUrl}|${endpoint.model}`
  let lastError: unknown = null
  for (let attempt = 0; attempt < attempts; attempt++) {
    const http = buildRequest(endpoint, request, completionTokensEndpoints.has(key) ? 'max_completion_tokens' : 'max_tokens')
    let response: Response
    try {
      response = await fetchImpl(http.url, {
        method: 'POST',
        headers: http.headers,
        body: JSON.stringify(http.body),
        signal: AbortSignal.timeout(options.timeoutMs ?? 120_000),
      })
    } catch (err) {
      lastError = err
      await sleep(1000 * 2 ** attempt)
      continue
    }
    if (response.ok) return parseCompletion(endpoint.api, await response.json())

    const body = await response.text()
    lastError = new EndpointError(response.status, body)
    if (response.status === 400 && endpoint.api === 'openai' && body.includes('max_completion_tokens') && !completionTokensEndpoints.has(key)) {
      completionTokensEndpoints.add(key)
      attempt--
      continue
    }
    if (response.status !== 429 && response.status < 500) throw lastError
    const retryAfter = Number(response.headers.get('retry-after'))
    await sleep(Number.isFinite(retryAfter) && retryAfter > 0 ? Math.min(retryAfter, 30) * 1000 : 1000 * 2 ** attempt)
  }
  throw lastError instanceof Error ? lastError : new Error(String(lastError))
}
