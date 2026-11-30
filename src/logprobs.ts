/**
 * Comparing two endpoints by the token logprobs of their greedy answers to the same prompts.
 *
 * The same weights on the same kind of engine choose the same tokens and report nearly the same
 * logprobs for them and their alternatives; another quantization shifts the logprobs and soon picks a
 * different token; another model differs from the first tokens on.
 *
 * Calibration (Qwen3-0.6B, greedy, first 32 tokens, top_logprobs 5) against a Q8_0 reference: the same
 * file on another machine scores about 0.10 with no diverged prompt, Q6_K about 0.30 (18% diverged),
 * Q4_K_M about 0.6 (68%), another model diverges on every prompt. The default thresholds sit between
 * "same file" and the nearest quant. They are a starting point: larger models and other engines may need
 * their own (compare two snapshots of an endpoint you trust to see its own noise).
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

export const DEFAULT_THRESHOLDS: LogprobThresholds = { maxScore: 0.18, maxDiverged: 0.25 }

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

/** Compare two sets of answers to the same prompts, in the same order (null: that prompt has no answer). */
export function compareLogprobAnswers(
  a: readonly (LogprobAnswer | null)[],
  b: readonly (LogprobAnswer | null)[],
  thresholds: LogprobThresholds = DEFAULT_THRESHOLDS,
): LogprobComparison {
  const deltas: number[] = []
  let compared = 0
  let diverged = 0
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    const answerA = a[i]
    const answerB = b[i]
    if (!answerA || !answerB) continue
    compared++
    const comparison = compareAnswers(answerA, answerB)
    if (comparison.meanDelta !== null) deltas.push(comparison.meanDelta)
    if (comparison.diverged) diverged++
  }
  const score = mean(deltas)
  const divergedFraction = compared === 0 ? null : diverged / compared
  const agree = compared < MIN_COMPARED_PROMPTS || divergedFraction === null
    ? null
    : divergedFraction <= thresholds.maxDiverged && (score === null || score <= thresholds.maxScore)
  return { compared, score, divergedFraction, agree }
}
