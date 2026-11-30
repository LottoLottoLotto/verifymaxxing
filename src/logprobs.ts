/**
 * Comparing two endpoints by the token logprobs of their greedy answers to the same prompts.
 *
 * The same weights on the same kind of engine choose the same tokens and report nearly the same
 * logprobs for them and their alternatives; another quantization shifts the logprobs and soon picks a
 * different token; another model differs from the first tokens on.
 *
 * Measurements (greedy, first 32 tokens, top_logprobs 5), as mean |Δlogprob| and share of diverged prompts.
 * Identical weights, which the thresholds must pass:
 * - the same server in the same cache state: 0 and 0%;
 * - Qwen3-0.6B Q8_0 on two machines: about 0.10 and 0%;
 * - Qwen3-4B Q4_K_M on llama.cpp, a prompt computed fresh against the same prompt from the prompt cache:
 *   0.02 on CPU alone, 0.19 to 0.30 where batches ran on a GPU and single tokens on the CPU, 0% diverged;
 * - the same Q4_K_M file on a CPU-only server against a GPU-assisted one: 0.23 and 10%.
 * Different weights, which they must catch:
 * - Qwen3-4B Q8_0 against Q4_K_M: 0.71 to 0.78 and 60%; Q4_K_M against Q2_K: 2.8 to 3.1 and 100%;
 * - Qwen3-0.6B Q8_0 against Q4_K_M: about 0.6 and 68%; against Q6_K: about 0.30 and 18%;
 * - another model: every prompt diverges.
 * The default score threshold, 0.35, clears the noise measured for identical weights and is half the
 * smallest difference between Q8_0 and Q4_K_M. A near-lossless step (Q8_0 to Q6_K) falls inside the
 * noise of running one file on different backends and is not told apart. The thresholds are a starting
 * point: compare two snapshots of an endpoint you trust to see its own noise.
 */

/** Tokens of each answer that are compared (the calibration's window). */
export const COMPARED_TOKENS = 32
/** Alternatives kept per token. */
export const TOP_LOGPROBS = 5
/** A differing token is a near-tie when each side lists the other's choice within this many nats of its own. */
export const NEAR_TIE_NATS = 0.5
/** Prompts both sides must have answered with logprobs for a verdict. */
export const MIN_COMPARED_PROMPTS = 3
/** Logprob entries an answer may lack and still count (some engines drop the entry of a whitespace token). */
export const MAX_MISSING_LOGPROBS = 2

export interface LogprobThresholds {
  /** Largest mean |Δlogprob| that still counts as the same weights. */
  maxScore: number
  /** Largest share of diverged prompts that still counts as the same weights. */
  maxDiverged: number
}

export const DEFAULT_THRESHOLDS: LogprobThresholds = { maxScore: 0.35, maxDiverged: 0.25 }

export interface TokenLogprob {
  token: string
  logprob: number
}

export interface AnswerToken extends TokenLogprob {
  top: TokenLogprob[]
}

/** One greedy answer: its first COMPARED_TOKENS tokens that are not whitespace only. */
export interface LogprobAnswer {
  tokens: AnswerToken[]
}

function logprobEntry(raw: unknown): TokenLogprob | null {
  if (!raw || typeof raw !== 'object') return null
  const { token, logprob } = raw as Record<string, unknown>
  return typeof token === 'string' && typeof logprob === 'number' && Number.isFinite(logprob) ? { token, logprob } : null
}

/**
 * The answer in an OpenAI-style chat completion (`choices[0].logprobs.content`), or null when it has no
 * usable logprobs: missing, empty, malformed, or more than MAX_MISSING_LOGPROBS entries short of the
 * completion tokens it reports. Whitespace-only tokens are left out, so an engine that drops one and an
 * engine that does not still line up.
 */
export function parseLogprobAnswer(body: unknown): LogprobAnswer | null {
  if (!body || typeof body !== 'object') return null
  const { choices, usage } = body as Record<string, unknown>
  const choice = Array.isArray(choices) ? choices[0] as Record<string, unknown> | undefined : undefined
  const logprobs = choice?.logprobs as Record<string, unknown> | null | undefined
  const content = logprobs?.content
  if (!Array.isArray(content) || content.length === 0) return null
  const generated = usage && typeof usage === 'object' ? (usage as Record<string, unknown>).completion_tokens : undefined
  if (typeof generated === 'number' && content.length < Math.min(generated, COMPARED_TOKENS) - MAX_MISSING_LOGPROBS) return null
  const tokens: AnswerToken[] = []
  for (const raw of content) {
    if (tokens.length === COMPARED_TOKENS) break
    const entry = logprobEntry(raw)
    if (!entry) return null
    if (entry.token.trim() === '') continue
    const top = (raw as Record<string, unknown>).top_logprobs
    tokens.push({ ...entry, top: Array.isArray(top) ? top.map(logprobEntry).filter(t => t !== null).slice(0, TOP_LOGPROBS) : [] })
  }
  return tokens.length > 0 ? { tokens } : null
}

export interface AnswerComparison {
  /** Mean over the equal-token positions of the mean |Δlogprob| of the alternatives both list (null: none). */
  meanDelta: number | null
  /** The first differing token is not a near-tie. */
  diverged: boolean
  /** Index of the first differing token (null: the answers agree token for token). */
  firstDifference: number | null
}

function topLogprobs(token: AnswerToken): Map<string, number> {
  const map = new Map<string, number>()
  for (const t of token.top) if (!map.has(t.token)) map.set(t.token, t.logprob)
  return map
}

function mean(values: readonly number[]): number | null {
  return values.length === 0 ? null : values.reduce((sum, v) => sum + v, 0) / values.length
}

/**
 * Chat-template control tokens (`<|message_model|>`, `<think>`): some engines report them among an
 * answer's tokens and others do not, for the same weights. They are left out of both sides, so the
 * answers line up on their text.
 */
const CONTROL_TOKEN = /^\s*(<\|[^<>]*\|>|<\/?think>)\s*$/

function textTokens(answer: LogprobAnswer): AnswerToken[] {
  return answer.tokens.filter(token => !CONTROL_TOKEN.test(token.token))
}

/**
 * Walk two answers token by token. While the tokens are equal, take the mean |Δlogprob| over the
 * alternatives both list at that position. At the first differing token stop: a near-tie when each
 * side's chosen token is in the other's alternatives within NEAR_TIE_NATS of that side's own choice,
 * otherwise diverged. One answer ending where the other goes on is not a divergence (the end of text has
 * no logprobs).
 */
export function compareAnswers(a: LogprobAnswer, b: LogprobAnswer): AnswerComparison {
  const tokensA = textTokens(a)
  const tokensB = textTokens(b)
  const positions: number[] = []
  const length = Math.min(tokensA.length, tokensB.length)
  for (let i = 0; i < length; i++) {
    const ta = tokensA[i]!
    const tb = tokensB[i]!
    const topA = topLogprobs(ta)
    const topB = topLogprobs(tb)
    if (ta.token !== tb.token) {
      const aChoiceInB = topB.get(ta.token)
      const bChoiceInA = topA.get(tb.token)
      const nearTie = aChoiceInB !== undefined && bChoiceInA !== undefined
        && Math.abs(tb.logprob - aChoiceInB) <= NEAR_TIE_NATS
        && Math.abs(ta.logprob - bChoiceInA) <= NEAR_TIE_NATS
      return { meanDelta: mean(positions), diverged: !nearTie, firstDifference: i }
    }
    const deltas: number[] = []
    for (const [token, logprob] of topA) {
      const other = topB.get(token)
      if (other !== undefined) deltas.push(Math.abs(logprob - other))
    }
    const delta = mean(deltas)
    if (delta !== null) positions.push(delta)
  }
  return { meanDelta: mean(positions), diverged: false, firstDifference: tokensA.length === tokensB.length ? null : length }
}

export interface LogprobComparison {
  /** Prompts both sides answered with logprobs. */
  compared: number
  /** Mean of the per-prompt mean deltas (null: none). */
  score: number | null
  /** Diverged prompts / compared prompts (null: none compared). */
  divergedFraction: number | null
  /** Within both thresholds; null when fewer than MIN_COMPARED_PROMPTS were compared. */
  agree: boolean | null
}

/** One prompt's answers from one side: every time it was asked (null: that ask gave no usable answer). */
export type PromptAsks = readonly (LogprobAnswer | null)[]

/** The closer of two comparisons: not diverged before diverged, then the smaller mean delta. */
function closer(x: AnswerComparison, y: AnswerComparison): AnswerComparison {
  if (x.diverged !== y.diverged) return x.diverged ? y : x
  return (x.meanDelta ?? Infinity) <= (y.meanDelta ?? Infinity) ? x : y
}

/**
 * Compare two sides' answers to the same prompts, in the same order. `a[i]` and `b[i]` are the asks of
 * prompt i on each side; a prompt is compared on the pair of asks that agree best.
 *
 * Why more than one ask: an engine with a prompt cache does not compute a prompt it has seen before
 * exactly as it computes a new one (see the measurements at the top: up to 0.30 on one llama.cpp setup,
 * and exactly 0 between two fresh or two cached evaluations). Asking twice puts a cached answer on each
 * side, so identical weights on one setup always have a pair in the same state; different weights differ
 * in every pair.
 */
export function compareLogprobAsks(
  a: readonly PromptAsks[],
  b: readonly PromptAsks[],
  thresholds: LogprobThresholds = DEFAULT_THRESHOLDS,
): LogprobComparison {
  const deltas: number[] = []
  let compared = 0
  let diverged = 0
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    let best: AnswerComparison | null = null
    for (const answerA of a[i] ?? []) {
      for (const answerB of b[i] ?? []) {
        if (!answerA || !answerB) continue
        const comparison = compareAnswers(answerA, answerB)
        best = best ? closer(best, comparison) : comparison
      }
    }
    if (!best) continue
    compared++
    if (best.meanDelta !== null) deltas.push(best.meanDelta)
    if (best.diverged) diverged++
  }
  const score = mean(deltas)
  const divergedFraction = compared === 0 ? null : diverged / compared
  const agree = compared < MIN_COMPARED_PROMPTS || divergedFraction === null
    ? null
    : divergedFraction <= thresholds.maxDiverged && (score === null || score <= thresholds.maxScore)
  return { compared, score, divergedFraction, agree }
}

/** Compare two sets of single answers to the same prompts (null: that prompt has no answer). */
export function compareLogprobAnswers(
  a: readonly (LogprobAnswer | null)[],
  b: readonly (LogprobAnswer | null)[],
  thresholds: LogprobThresholds = DEFAULT_THRESHOLDS,
): LogprobComparison {
  return compareLogprobAsks(a.map(answer => [answer]), b.map(answer => [answer]), thresholds)
}
