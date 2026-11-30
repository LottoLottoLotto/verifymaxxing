/**
 * A snapshot: what one endpoint answered to a probe set at one moment, kept as a JSON file so it can be
 * compared with another endpoint's, or with the same endpoint's months later.
 */
import { COMPARED_TOKENS, TOP_LOGPROBS, type LogprobAnswer } from './logprobs.js'
import { probeSetHash, type ProbeSet } from './probes.js'
import { complete, EndpointError, type ApiKind, type CompleteOptions, type Completion, type CompletionRequest, type Endpoint } from './providers.js'
import { normalizeAnswer } from './sampling.js'

export const VERSION = '0.1.0'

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
  logprobs: { params: LogprobParams; answers: (LogprobAnswer | null)[]; repeats?: (LogprobAnswer | null)[]; promptTokens: (number | null)[] } | null
  /**
   * Normalised sampled answers per sampling prompt. `failed`: requests that got no response. `empty`:
   * responses without answer text (a reasoning model that ran out of tokens while thinking); neither is
   * counted as an answer. `promptTokens`: as for logprobs, per sampling prompt. null: not taken.
   */
  sampling: { params: SamplingParams; answers: string[][]; failed: number; empty: number; promptTokens: (number | null)[] } | null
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
  const method = options.method ?? 'auto'
  const samples = options.samples ?? 40
  const concurrency = options.concurrency ?? 4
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

  const logprobTasks = wantLogprobs
    ? probes.logprobs.map((messages, i) => async () => {
        const completion = i === 0 && first ? first : await ask(logprobRequest(messages))
        let repeat: LogprobAnswer | null = null
        try {
          repeat = (await ask(logprobRequest(messages))).logprobs
        } catch {
          // The first answer stands alone.
        }
        return { completion, repeat }
      })
    : []
  const samplingTasks = wantSampling
    ? probes.sampling.flatMap(messages => Array.from({ length: samples }, () => async () =>
        await ask({ messages, maxTokens: samplingParams.maxTokens, temperature: samplingParams.temperature, topLogprobs: null })))
    : []

  const total = logprobTasks.length + samplingTasks.length
  let done = 0
  const progress = () => options.onProgress?.(++done, total)
  const logprobResults = await runPool(logprobTasks, concurrency, progress)
  const samplingResults = await runPool(samplingTasks, concurrency, progress)

  let logprobs: Snapshot['logprobs'] = null
  if (wantLogprobs) {
    for (const result of logprobResults) if (result instanceof Error) options.onFailure?.(result)
    const answers = logprobResults.map(result => result instanceof Error ? null : result.completion.logprobs)
    if (answers.every(answer => answer === null)) {
      const error = logprobResults.find(result => result instanceof Error)
      throw new Error(`the endpoint gave no answer with logprobs${error instanceof Error ? ` (${error.message})` : ''}; use --method sample`)
    }
    logprobs = {
      params: logprobParams,
      answers,
      repeats: logprobResults.map(result => result instanceof Error ? null : result.repeat),
      promptTokens: logprobResults.map(result => result instanceof Error ? null : result.completion.promptTokens),
    }
  }

  let sampling: Snapshot['sampling'] = null
  if (wantSampling) {
    const answers: string[][] = probes.sampling.map(() => [])
    const promptTokens: (number | null)[] = probes.sampling.map(() => null)
    let failed = 0
    let empty = 0
    samplingResults.forEach((result, i) => {
      const prompt = Math.floor(i / samples)
      if (result instanceof Error) {
        failed++
        options.onFailure?.(result)
        return
      }
      promptTokens[prompt] ??= result.promptTokens
      const answer = normalizeAnswer(result.text)
      if (answer === '') empty++
      else answers[prompt]!.push(answer)
    })
    if (samplingResults.length > 0 && failed === samplingResults.length) {
      throw samplingResults[0] instanceof Error ? samplingResults[0] : new Error('every sampling request failed')
    }
    sampling = { params: samplingParams, answers, failed, empty, promptTokens }
  }

  return {
    format: 1,
    tool: 'verifymaxxing',
    version: VERSION,
    createdAt: (options.now ?? new Date()).toISOString(),
    label: options.label ?? null,
    endpoint: { api: endpoint.api, baseUrl: endpoint.baseUrl, model: endpoint.model, ...(endpoint.extraBody && { extraBody: endpoint.extraBody }) },
    probeSet: { id: probes.id, hash: probeSetHash(probes) },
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
