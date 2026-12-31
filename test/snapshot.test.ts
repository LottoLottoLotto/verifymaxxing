import assert from 'node:assert/strict'
import test from 'node:test'
import { compareSnapshots, formatReport } from '../src/compare.js'
import { BUILTIN_PROBES, parseProbeSet, probeSetHash, type ProbeSet } from '../src/probes.js'
import type { Endpoint } from '../src/providers.js'
import { seededRandom } from '../src/sampling.js'
import { parseSnapshot, takeSnapshot, type Snapshot, type SnapshotOptions } from '../src/snapshot.js'

interface FakeModel {
  /** Added to every logprob: a small shift is another machine, a large one another quantization. */
  logprobShift: number
  /** How logprob requests are answered. */
  logprobs: 'reported' | 'absent' | 'refused'
  /** Weight of each sampled answer. */
  answers: Record<string, number>
  seed: number
  /** Tokens of a system prompt the endpoint adds to every request without saying so. */
  hiddenPromptTokens?: number
  /** Tokens its tokenizer makes of a word (another model family has another tokenizer). */
  tokensPerWord?: number
  /** Upstream providers an aggregator spreads the requests over, in turn. */
  upstream?: string[]
  /** Added to the logprobs of a prompt the server has answered before: an engine's prompt cache at work. */
  cachedShift?: number
}

const BASE: FakeModel = { logprobShift: 0, logprobs: 'reported', answers: { blue: 5, red: 3, green: 2 }, seed: 1 }

/** A fetch that serves `model` on both API styles and records what it was sent. */
function serve(model: FakeModel) {
  const random = seededRandom(model.seed)
  const requests: { url: string; headers: Record<string, string>; body: Record<string, unknown> }[] = []
  const seen = new Set<string>()
  const sample = () => {
    const entries = Object.entries(model.answers)
    let at = random() * entries.reduce((sum, [, weight]) => sum + weight, 0)
    for (const [answer, weight] of entries) {
      at -= weight
      if (at < 0) return answer
    }
    return entries.at(-1)![0]
  }
  const fetchImpl = (async (url: string | URL | Request, init?: RequestInit) => {
    const body = JSON.parse(String(init?.body)) as Record<string, unknown>
    requests.push({ url: String(url), headers: init?.headers as Record<string, string>, body })
    const words = (body.messages as { content: string }[]).reduce((sum, message) => sum + message.content.split(' ').length, 0)
    const prompt_tokens = Math.round(words * (model.tokensPerWord ?? 1)) + (model.hiddenPromptTokens ?? 0)
    if (String(url).endsWith('/v1/messages')) {
      return Response.json({ model: 'fake-20260101', content: [{ type: 'text', text: sample() }] })
    }
    if (body.logprobs && model.logprobs === 'refused') return Response.json({ error: 'logprobs are not supported' }, { status: 400 })
    if (body.logprobs && model.logprobs === 'reported') {
      const prompt = (body.messages as { content: string }[]).at(-1)!.content
      const tokens = prompt.split(' ').slice(0, 12)
      const entry = (token: string, i: number) => {
        const logprob = -0.1 - (i % 3) * 0.2 + model.logprobShift + (seen.has(prompt) ? model.cachedShift ?? 0 : 0)
        return { token, logprob, top_logprobs: [{ token, logprob }, { token: `${token}~`, logprob: logprob - 1.5 }] }
      }
      const response = Response.json({ model: 'fake', choices: [{ message: { content: tokens.join(' ') }, logprobs: { content: tokens.map(entry) } }], usage: { prompt_tokens, completion_tokens: tokens.length } })
      seen.add(prompt)
      return response
    }
    const provider = model.upstream?.[requests.length % model.upstream.length]
    return Response.json({ model: 'fake', ...(provider && { provider }), choices: [{ message: { content: body.logprobs ? 'An answer.' : sample() } }], usage: { prompt_tokens } })
  }) as typeof fetch
  return { fetchImpl, requests }
}

const endpoint: Endpoint = { api: 'openai', baseUrl: 'https://fake.test/v1', model: 'fake', apiKey: 'sk-secret' }

async function snapshotOf(model: FakeModel, options: SnapshotOptions = {}, at: Endpoint = endpoint, probes: ProbeSet = BUILTIN_PROBES, server = serve(model)): Promise<{ snapshot: Snapshot; requests: number }> {
  const before = server.requests.length
  const snapshot = await takeSnapshot(at, probes, { ...options, http: { fetchImpl: server.fetchImpl, sleep: async () => {} } })
  return { snapshot, requests: server.requests.length - before }
}

test('an endpoint that reports logprobs is fingerprinted by them, each prompt asked twice', async () => {
  const { snapshot, requests } = await snapshotOf(BASE)
  assert.equal(requests, 2 * BUILTIN_PROBES.logprobs.length)
  assert.equal(snapshot.sampling, null)
  assert.equal(snapshot.logprobs!.answers.filter(a => a !== null).length, BUILTIN_PROBES.logprobs.length)
  assert.equal(snapshot.logprobs!.repeats!.filter(a => a !== null).length, BUILTIN_PROBES.logprobs.length)
  assert.deepEqual(snapshot.reported.models, { fake: requests })
})

test('an engine that computes cached prompts differently is not mistaken for other weights', async () => {
  // Seen on llama.cpp: a prompt answered from the prompt cache scored up to 0.30 against the same prompt
  // computed fresh; an engine could be worse. The first snapshot of a fresh server has fresh first
  // answers; a later one has only cached answers.
  const model: FakeModel = { ...BASE, cachedShift: 0.5 }
  const server = serve(model)
  const first = (await snapshotOf(model, {}, endpoint, BUILTIN_PROBES, server)).snapshot
  const later = (await snapshotOf(model, {}, endpoint, BUILTIN_PROBES, server)).snapshot
  const report = compareSnapshots(first, later)
  assert.equal(report.verdict, 'same')
  assert.equal(report.logprobs!.score, 0)

  // Without the second ask the two would be called different, which is what the repeats are for.
  const once = (snapshot: Snapshot): Snapshot => ({ ...snapshot, logprobs: { ...snapshot.logprobs!, repeats: undefined } })
  assert.equal(compareSnapshots(once(first), once(later)).verdict, 'different')

  // Other weights still differ in every pairing of asks, as long as they differ by more than the cache
  // does (measured: at most 0.30 for the cache, at least 0.7 for Q8 against Q4).
  const other = (await snapshotOf({ ...model, logprobShift: 1.5 })).snapshot
  assert.equal(compareSnapshots(first, other).verdict, 'different')
})

test('an endpoint without logprobs is sampled, whether it ignores or refuses the request for them', async () => {
  for (const logprobs of ['absent', 'refused'] as const) {
    const { snapshot } = await snapshotOf({ ...BASE, logprobs }, { samples: 12 })
    assert.equal(snapshot.logprobs, null, logprobs)
    assert.deepEqual(snapshot.sampling!.answers.map(a => a.length), BUILTIN_PROBES.sampling.map(() => 12), logprobs)
    assert.ok(snapshot.sampling!.answers.flat().every(answer => answer in BASE.answers))
  }
  await assert.rejects(snapshotOf({ ...BASE, logprobs: 'absent' }, { method: 'logprobs' }), /no answer with logprobs/)
})

test('logprob snapshots tell the same weights from another quantization', async () => {
  const reference = (await snapshotOf(BASE)).snapshot
  const otherMachine = (await snapshotOf({ ...BASE, logprobShift: 0.08 })).snapshot
  const otherQuant = (await snapshotOf({ ...BASE, logprobShift: 0.7 })).snapshot
  assert.equal(compareSnapshots(reference, otherMachine).verdict, 'same')
  const report = compareSnapshots(reference, otherQuant)
  assert.equal(report.verdict, 'different')
  assert.ok(Math.abs(report.logprobs!.score! - 0.7) < 1e-9)
})

test('sampled snapshots tell a model from one that answers differently, through the Anthropic API too', async () => {
  const claude: Endpoint = { api: 'anthropic', baseUrl: 'https://fake.test', model: 'claude', apiKey: 'ak-secret' }
  const august = (await snapshotOf({ ...BASE, seed: 1 }, { samples: 40 }, claude)).snapshot
  const sameLater = (await snapshotOf({ ...BASE, seed: 2 }, { samples: 40 }, claude)).snapshot
  const changedLater = (await snapshotOf({ ...BASE, seed: 3, answers: { blue: 2, red: 3, green: 2, teal: 4 } }, { samples: 40 }, claude)).snapshot

  assert.equal(august.logprobs, null)
  assert.deepEqual(august.reported.models, { 'fake-20260101': BUILTIN_PROBES.sampling.length * 40 })
  assert.equal(compareSnapshots(august, sameLater).verdict, 'same')
  const report = compareSnapshots(august, changedLater)
  assert.equal(report.verdict, 'different')
  assert.ok(report.sampling!.pValue! <= 0.001)
})

test('a snapshot survives its file and never holds the API key', async () => {
  const { snapshot } = await snapshotOf(BASE, { method: 'both', samples: 10, label: 'run 1', now: new Date('2026-08-13T10:00:00Z') })
  const text = JSON.stringify(snapshot)
  assert.ok(!text.includes('sk-secret'))
  const read = parseSnapshot(JSON.parse(text))
  assert.equal(read.createdAt, '2026-08-13T10:00:00.000Z')
  assert.equal(compareSnapshots(read, snapshot).verdict, 'same')
  assert.throws(() => parseSnapshot({ tool: 'verifymaxxing', format: 2 }), /format 2/)
  assert.throws(() => parseSnapshot({ some: 'json' }), /not a vmx snapshot/)
})

test('snapshots that are not comparable are not compared', async () => {
  const own = parseProbeSet({ id: 'own', logprobs: BUILTIN_PROBES.logprobs.slice(0, 4), sampling: BUILTIN_PROBES.sampling.slice(0, 2) })
  assert.notEqual(probeSetHash(own), probeSetHash(BUILTIN_PROBES))
  const builtin = (await snapshotOf(BASE)).snapshot
  const ownSet = (await snapshotOf(BASE, {}, endpoint, own)).snapshot
  assert.throws(() => compareSnapshots(builtin, ownSet), /different prompts/)

  const cool = (await snapshotOf(BASE, { method: 'sample', samples: 12, samplingTemperature: 0.5 })).snapshot
  const standard = (await snapshotOf(BASE, { method: 'sample', samples: 12 })).snapshot
  const report = compareSnapshots(cool, standard)
  assert.equal(report.verdict, 'inconclusive')
  assert.match(report.notes.join('\n'), /different sampling settings/)

  const mixed = compareSnapshots(builtin, standard)
  assert.equal(mixed.verdict, 'inconclusive', 'one has logprobs only, the other samples only')
  assert.throws(() => parseProbeSet({ id: 'x', logprobs: [[{ role: 'robot', content: 'hi' }]], sampling: [] }), /logprobs/)
})

test('a changed model name in the responses is pointed out', async () => {
  const before = (await snapshotOf(BASE)).snapshot
  const after: Snapshot = { ...before, reported: { models: { 'fake-v2': 10 }, systemFingerprints: {} } }
  assert.match(compareSnapshots(before, after).notes.join('\n'), /different model names: fake \/ fake-v2/)
})

test('an aggregator spreading one model over several providers is pointed out', async () => {
  const pin = { provider: { only: ['alpha'], allow_fallbacks: false } }
  const pinned = (await snapshotOf({ ...BASE, logprobs: 'absent', upstream: ['alpha'] }, { samples: 12 }, { ...endpoint, extraBody: pin })).snapshot
  assert.deepEqual(pinned.endpoint.extraBody, pin)
  assert.deepEqual(Object.keys(pinned.reported.providers!), ['alpha'])

  const unpinned = (await snapshotOf({ ...BASE, logprobs: 'absent', upstream: ['alpha', 'beta'], seed: 2 }, { samples: 12 })).snapshot
  const notes = compareSnapshots(pinned, unpinned).notes.join('\n')
  assert.match(notes, /different upstream providers answered: alpha \/ alpha, beta/)
  assert.match(notes, /B was answered by several upstream providers \(alpha, beta\)/)
  assert.match(notes, /different extra request fields/)
  assert.deepEqual(compareSnapshots(pinned, pinned).notes, [])
})

test('responses without answer text are counted apart, not as an answer', async () => {
  // A reasoning model cut off while thinking returns no text; half of this one's responses are like that.
  const { snapshot } = await snapshotOf({ ...BASE, logprobs: 'absent', answers: { blue: 1, '': 1 } }, { samples: 20 })
  const sampling = snapshot.sampling!
  assert.ok(sampling.answers.flat().every(answer => answer === 'blue'))
  assert.ok(sampling.empty > 60 && sampling.empty < 180, `${sampling.empty} empty of ${BUILTIN_PROBES.sampling.length * 20}`)
  assert.equal(sampling.answers.flat().length + sampling.empty, BUILTIN_PROBES.sampling.length * 20)
  assert.equal(sampling.failed, 0)
})

test('a hidden system prompt is told apart from a changed model', async () => {
  const changedAnswers = { blue: 2, red: 3, green: 2, teal: 4 }
  const before = (await snapshotOf(BASE, { method: 'both', samples: 40 })).snapshot

  // The same input, other answers: the model (or how it is run) changed.
  const otherModel = compareSnapshots(before, (await snapshotOf({ ...BASE, seed: 2, answers: changedAnswers, logprobShift: 0.4 }, { method: 'both', samples: 40 })).snapshot)
  assert.equal(otherModel.verdict, 'different')
  assert.deepEqual(otherModel.input, { kind: 'same', compared: BUILTIN_PROBES.logprobs.length + BUILTIN_PROBES.sampling.length, differing: 0, offset: 0 })

  // Other answers, and 30 more prompt tokens on every request: a system prompt was added, so the
  // difference cannot be put down to the model.
  const withSystemPrompt = (await snapshotOf({ ...BASE, seed: 3, answers: changedAnswers, hiddenPromptTokens: 30 }, { method: 'both', samples: 40 })).snapshot
  const hidden = compareSnapshots(before, withSystemPrompt)
  assert.equal(hidden.verdict, 'different')
  assert.equal(hidden.input.kind, 'prefix')
  assert.equal(hidden.input.offset, 30)
  assert.match(formatReport(hidden, before, withSystemPrompt), /not like for like[\s\S]*B read 30 more prompt tokens than A on every one/)
  assert.equal(compareSnapshots(withSystemPrompt, before).input.offset, -30)

  // Counts that differ by varying amounts: another tokenizer.
  const otherTokenizer = compareSnapshots(before, (await snapshotOf({ ...BASE, tokensPerWord: 1.5 })).snapshot)
  assert.equal(otherTokenizer.input.kind, 'varies')

  // An endpoint that states no prompt tokens leaves it open.
  const claude: Endpoint = { api: 'anthropic', baseUrl: 'https://fake.test', model: 'claude', apiKey: null }
  const silent = (await snapshotOf(BASE, { samples: 12 }, claude)).snapshot
  assert.equal(compareSnapshots(silent, silent).input.kind, 'unknown')
})

test('sequential alpha-spending early-stops on a swapped model and completes on the same model', async () => {
  const claude: Endpoint = { api: 'anthropic', baseUrl: 'https://fake.test', model: 'claude', apiKey: 'ak-secret' }
  const reference = (await snapshotOf({ ...BASE, seed: 10 }, { samples: 40 }, claude)).snapshot

  // Clearly different distribution stops at stage 1 (10 samples/prompt = 160 requests instead of 640!)
  const swapped = await snapshotOf(
    { ...BASE, seed: 11, answers: { lantern: 9, river: 1 } },
    { samples: 40, against: reference },
    claude,
  )
  assert.equal(swapped.snapshot.sampling!.earlyStoppedAt, 10)
  assert.equal(swapped.requests, BUILTIN_PROBES.sampling.length * 10)
  assert.equal(compareSnapshots(reference, swapped.snapshot).verdict, 'different')

  // Identical distribution does NOT false-stop early: runs all 40 samples/prompt and agrees
  const same = await snapshotOf({ ...BASE, seed: 12 }, { samples: 40, against: reference }, claude)
  assert.equal(same.snapshot.sampling!.earlyStoppedAt, undefined)
  assert.equal(same.requests, BUILTIN_PROBES.sampling.length * 40)
  assert.equal(compareSnapshots(reference, same.snapshot).verdict, 'same')
})
