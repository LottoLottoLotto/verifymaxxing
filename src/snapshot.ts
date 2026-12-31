/**
 * A snapshot: what one endpoint answered to a probe set at one moment, kept as a JSON file so it can be
 * compared with another endpoint's, or with the same endpoint's months later.
 */
import { COMPARED_TOKENS, compareLogprobAsks, DEFAULT_THRESHOLDS, TOP_LOGPROBS, type LogprobAnswer, type LogprobThresholds } from './logprobs.js'
import { probeSetHash, type ProbeSet } from './probes.js'
import { complete, EndpointError, type ApiKind, type CompleteOptions, type Completion, type CompletionRequest, type Endpoint } from './providers.js'
import { alphaSpendingSchedule, compareSamples, normalizeAnswer, sequentialStages } from './sampling.js'

export const VERSION = '0.2.0'

export interface LogprobParams {
  maxTokens: number
  topLogprobs: number
  comparedTokens: number
}

export interface SamplingParams {
  maxTokens: number
  /** null: the endpoint's default temperature. */
  temperature: number | null
}

export interface Snapshot {
  format: 1
  tool: 'verifymaxxing'
  version: string
  createdAt: string
  label: string | null
  /** Where it was taken and with which extra request fields; the API key is never stored. */
  endpoint: { api: ApiKind; baseUrl: string; model: string; extraBody?: Record<string, unknown> }
  probeSet: { id: string; hash: string }
  /**
   * How often each model name, system fingerprint and upstream provider (as an aggregator names it) was
   * stated in the responses.
   */
  reported: { models: Record<string, number>; systemFingerprints: Record<string, number>; providers?: Record<string, number> }
  /**
   * Greedy answers with logprobs, one per logprob prompt (null: no usable answer). `repeats`: the answer
   * to the same prompt asked again at once, which an endpoint with a prompt cache computes from its cache
   * (see compareLogprobAsks). `promptTokens`: the input tokens the endpoint said it read for each prompt
   * (null: not stated). null: not taken.
   */
  logprobs: { params: LogprobParams; answers: (LogprobAnswer | null)[]; repeats?: (LogprobAnswer | null)[]; promptTokens: (number | null)[]; earlyStoppedAt?: number } | null
  /**
   * Normalised sampled answers per sampling prompt. `failed`: requests that got no response. `empty`:
   * responses without answer text (a reasoning model that ran out of tokens while thinking); neither is
   * counted as an answer. `promptTokens`: as for logprobs, per sampling prompt. null: not taken.
   */
  sampling: { params: SamplingParams; answers: string[][]; failed: number; empty: number; promptTokens: (number | null)[]; earlyStoppedAt?: number } | null
}

/** `auto`: logprobs when the endpoint reports them, otherwise sampling. */
export type Method = 'auto' | 'logprobs' | 'sample' | 'both'

export interface SnapshotOptions {
  method?: Method
  /** Samples per sampling prompt. */
  samples?: number
  concurrency?: number
  logprobMaxTokens?: number
  samplingMaxTokens?: number
  samplingTemperature?: number | null
  label?: string | null
  now?: Date
  http?: CompleteOptions
  /**
   * Optional reference snapshot for sequential early-stopping:
   * - logprobs stops deterministically once diverged prompts already exceed `maxDiverged * totalPrompts`;
   * - sampling evaluates alpha-spending checkpoints (`10 -> 20 -> 40`) so swapped models stop early
   *   while preserving overall false-positive rate <= `alpha`.
   */
  against?: Snapshot
  alpha?: number
  thresholds?: LogprobThresholds
  /** Called after each finished request. */
  onProgress?: (done: number, total: number) => void
  /** Called for each request that got no response once its retries were spent. */
  onFailure?: (error: Error) => void
}

/**
 * Token limit of a sampled answer. The answers are a word or two; the room is for reasoning models, which
 * think first (some 50 to 100 tokens on these prompts) and answer nothing when cut off before the answer.
 */
export const DEFAULT_SAMPLING_MAX_TOKENS = 512

/** Runs `tasks` with at most `limit` at once; results in task order (a failed task's is its error). */
async function runPool<T>(tasks: readonly (() => Promise<T>)[], limit: number, onDone: () => void): Promise<(T | Error)[]> {
  const results = new Array<T | Error>(tasks.length)
  let next = 0
  async function worker() {
    for (;;) {
      const index = next++
      const task = tasks[index]
      if (!task) return
      try {
        results[index] = await task()
      } catch (err) {
        results[index] = err instanceof Error ? err : new Error(String(err))
      }
      onDone()
    }
  }
  await Promise.all(Array.from({ length: Math.max(1, Math.min(limit, tasks.length)) }, worker))
  return results
}

function count(into: Record<string, number>, value: string | null) {
  if (value !== null) into[value] = (into[value] ?? 0) + 1
}

/** Take a snapshot of `endpoint` with `probes`. Throws when the endpoint gives nothing usable. */
export async function takeSnapshot(endpoint: Endpoint, probes: ProbeSet, options: SnapshotOptions = {}): Promise<Snapshot> {
  const hash = probeSetHash(probes)
  if (options.against && options.against.probeSet.hash !== hash) {
    throw new Error(`the reference snapshot answered different prompts (${options.against.probeSet.id} ${options.against.probeSet.hash} vs ${probes.id} ${hash})`)
  }
  const method = options.method ?? 'auto'
  const samples = options.samples ?? 40
  const concurrency = options.concurrency ?? 4
  const alpha = options.alpha ?? 0.001
  const thresholds = options.thresholds ?? DEFAULT_THRESHOLDS
  const logprobParams: LogprobParams = { maxTokens: options.logprobMaxTokens ?? 64, topLogprobs: TOP_LOGPROBS, comparedTokens: COMPARED_TOKENS }
  const samplingParams: SamplingParams = { maxTokens: options.samplingMaxTokens ?? DEFAULT_SAMPLING_MAX_TOKENS, temperature: options.samplingTemperature ?? null }
  const providers: Record<string, number> = {}
  const reported: Snapshot['reported'] = { models: {}, systemFingerprints: {}, providers }

  const ask = async (request: CompletionRequest): Promise<Completion> => {
    const completion = await complete(endpoint, request, options.http)
    count(reported.models, completion.reportedModel)
    count(reported.systemFingerprints, completion.systemFingerprint)
    count(providers, completion.provider)
    return completion
  }
  const logprobRequest = (messages: CompletionRequest['messages']): CompletionRequest =>
    ({ messages, maxTokens: logprobParams.maxTokens, temperature: 0, topLogprobs: logprobParams.topLogprobs })

  // Whether the endpoint reports logprobs, from the first logprob prompt (its answer is kept).
  let first: Completion | null = null
  let wantLogprobs = method === 'logprobs' || method === 'both'
  if (method === 'auto' && endpoint.api === 'openai' && probes.logprobs.length > 0) {
    try {
      first = await ask(logprobRequest(probes.logprobs[0]!))
      wantLogprobs = first.logprobs !== null
    } catch (err) {
      // A request the endpoint refuses (logprobs or temperature 0 unsupported) means sampling; anything else is real.
      if (!(err instanceof EndpointError) || err.status >= 500 || err.status === 401 || err.status === 403 || err.status === 429) throw err
    }
  }
  const wantSampling = method === 'sample' || method === 'both' || (method === 'auto' && !wantLogprobs)

  const plannedTotal = (wantLogprobs ? probes.logprobs.length : 0) + (wantSampling ? probes.sampling.length * samples : 0)
  let done = 0
  const progress = () => options.onProgress?.(++done, plannedTotal)

  let logprobs: Snapshot['logprobs'] = null
  if (wantLogprobs) {
    const makeTask = (messages: CompletionRequest['messages'], i: number) => async () => {
      const completion = i === 0 && first ? first : await ask(logprobRequest(messages))
      let repeat: LogprobAnswer | null = null
      try {
        repeat = (await ask(logprobRequest(messages))).logprobs
      } catch {
        // The first answer stands alone.
      }
      return { completion, repeat }
    }
    const refLp = options.against?.logprobs
    const maxAllowedDiverged = Math.floor(probes.logprobs.length * thresholds.maxDiverged)
    const canEarlyStopLp = Boolean(refLp && JSON.stringify(refLp.params) === JSON.stringify(logprobParams) && probes.logprobs.length > maxAllowedDiverged + 1)

    const logprobResults: ({ completion: Completion; repeat: LogprobAnswer | null } | Error | null)[] = probes.logprobs.map(() => null)
    let lpEarlyStoppedAt: number | undefined
    if (canEarlyStopLp && refLp) {
      // Check first (maxAllowedDiverged + 1) prompts (minimum 3); if already > maxAllowedDiverged diverge, stop!
      const checkCut = Math.max(3, maxAllowedDiverged + 1)
      const headTasks = probes.logprobs.slice(0, checkCut).map((m, i) => makeTask(m, i))
      const headRes = await runPool(headTasks, concurrency, progress)
      headRes.forEach((r, i) => { logprobResults[i] = r })
      const asksRef = refLp.answers.slice(0, checkCut).map((a, i) => [a, refLp.repeats?.[i] ?? null])
      const asksCur = headRes.map(r => r instanceof Error || !r ? [null, null] : [r.completion.logprobs, r.repeat])
      const interim = compareLogprobAsks(asksRef, asksCur, thresholds)
      const divergedCount = interim.divergedFraction === null ? 0 : Math.round(interim.divergedFraction * interim.compared)
      if (interim.compared >= 3 && divergedCount > maxAllowedDiverged) {
        lpEarlyStoppedAt = checkCut
      } else {
        const tailTasks = probes.logprobs.slice(checkCut).map((m, off) => makeTask(m, checkCut + off))
        const tailRes = await runPool(tailTasks, concurrency, progress)
        tailRes.forEach((r, off) => { logprobResults[checkCut + off] = r })
      }
    } else {
      const allRes = await runPool(probes.logprobs.map((m, i) => makeTask(m, i)), concurrency, progress)
      allRes.forEach((r, i) => { logprobResults[i] = r })
    }

    for (const result of logprobResults) if (result instanceof Error) options.onFailure?.(result)
    const evaluated = logprobResults.slice(0, lpEarlyStoppedAt ?? logprobResults.length)
    const answers = evaluated.map(result => (result instanceof Error || result === null) ? null : result.completion.logprobs)
    if (answers.every(answer => answer === null)) {
      const error = evaluated.find(result => result instanceof Error)
      throw new Error(`the endpoint gave no answer with logprobs${error instanceof Error ? ` (${error.message})` : ''}; use --method sample`)
    }
    logprobs = {
      params: logprobParams,
      answers: logprobResults.map(result => (result instanceof Error || result === null) ? null : result.completion.logprobs),
      repeats: logprobResults.map(result => (result instanceof Error || result === null) ? null : result.repeat),
      promptTokens: logprobResults.map(result => (result instanceof Error || result === null) ? null : result.completion.promptTokens),
      ...(lpEarlyStoppedAt !== undefined && { earlyStoppedAt: lpEarlyStoppedAt }),
    }
  }

  let sampling: Snapshot['sampling'] = null
  if (wantSampling) {
    const answers: string[][] = probes.sampling.map(() => [])
    const promptTokens: (number | null)[] = probes.sampling.map(() => null)
    let failed = 0
    let empty = 0
    let totalAttempted = 0
    let smEarlyStoppedAt: number | undefined

    const refSm = options.against?.sampling
    const canEarlyStopSm = Boolean(refSm && JSON.stringify(refSm.params) === JSON.stringify(samplingParams))
    const stages = canEarlyStopSm ? sequentialStages(samples) : [samples]
    const stageAlphas = alphaSpendingSchedule(alpha, stages)

    let prevTarget = 0
    for (let si = 0; si < stages.length; si++) {
      const targetN = stages[si]!
      const batchN = targetN - prevTarget
      prevTarget = targetN
      const stageTasks = probes.sampling.flatMap((messages, promptIdx) =>
        Array.from({ length: batchN }, () => async () => ({
          promptIdx,
          completion: await ask({ messages, maxTokens: samplingParams.maxTokens, temperature: samplingParams.temperature, topLogprobs: null }),
        })),
      )
      totalAttempted += stageTasks.length
      const stageResults = await runPool(stageTasks, concurrency, progress)
      for (const result of stageResults) {
        if (result instanceof Error) {
          failed++
          options.onFailure?.(result)
          continue
        }
        promptTokens[result.promptIdx] ??= result.completion.promptTokens
        const answer = normalizeAnswer(result.completion.text)
        if (answer === '') empty++
        else answers[result.promptIdx]!.push(answer)
      }
      if (canEarlyStopSm && refSm && si + 1 < stages.length) {
        const interim = compareSamples(refSm.answers, answers, { seed: 1 })
        if (interim.pValue !== null && interim.pValue <= stageAlphas[si]!) {
          smEarlyStoppedAt = targetN
          break
        }
      }
    }
    if (totalAttempted > 0 && failed === totalAttempted) {
      throw new Error('every sampling request failed')
    }
    sampling = {
      params: samplingParams,
      answers,
      failed,
      empty,
      promptTokens,
      ...(smEarlyStoppedAt !== undefined && { earlyStoppedAt: smEarlyStoppedAt }),
    }
  }

  return {
    format: 1,
    tool: 'verifymaxxing',
    version: VERSION,
    createdAt: (options.now ?? new Date()).toISOString(),
    label: options.label ?? null,
    endpoint: { api: endpoint.api, baseUrl: endpoint.baseUrl, model: endpoint.model, ...(endpoint.extraBody && { extraBody: endpoint.extraBody }) },
    probeSet: { id: probes.id, hash },
    reported,
    logprobs,
    sampling,
  }
}

/** A snapshot read from a file's JSON; throws when it is not one this version reads. */
export function parseSnapshot(json: unknown): Snapshot {
  const snapshot = json as Partial<Snapshot> | null
  if (!snapshot || typeof snapshot !== 'object' || snapshot.tool !== 'verifymaxxing') throw new Error('not a vmx snapshot')
  if (snapshot.format !== 1) throw new Error(`snapshot format ${String(snapshot.format)} is not supported by this version (reads format 1)`)
  if (!snapshot.probeSet || !snapshot.endpoint || (!snapshot.logprobs && !snapshot.sampling)) throw new Error('snapshot is incomplete')
  return snapshot as Snapshot
}
