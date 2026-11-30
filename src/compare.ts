/** Comparing two snapshots: by logprobs where both have them, by sampled answers where both have them. */
import { compareLogprobAsks, DEFAULT_THRESHOLDS, MIN_COMPARED_PROMPTS, type LogprobComparison, type LogprobThresholds } from './logprobs.js'
import { compareSamples, MIN_SAMPLES, type SamplingComparison } from './sampling.js'
import type { Snapshot } from './snapshot.js'

/**
 * `different`: the two snapshots do not come from the same model served the same way.
 * `same`: no difference was found. With logprobs that is strong evidence of the same weights; with
 * sampling it only means none showed at this number of samples.
 * `inconclusive`: too little in common to say.
 */
export type Verdict = 'different' | 'same' | 'inconclusive'

export interface CompareOptions {
  thresholds?: LogprobThresholds
  /** A sampling p-value at or below this is a difference. */
  alpha?: number
  permutations?: number
  seed?: number
}

/**
 * Whether both sides read the same input, from the prompt tokens each endpoint said it read for the same
 * request. A difference means a system prompt, chat template or tokenizer differs, so a difference in the
 * answers cannot be put down to the weights.
 * - `same`: equal on every compared prompt.
 * - `prefix`: one side read the same number of extra tokens on every prompt (`offset`, B minus A): an
 *   added system prompt or another template.
 * - `varies`: the counts differ by varying amounts: another tokenizer, so another model family.
 * - `unknown`: no prompt for which both sides stated a count.
 */
export interface InputComparison {
  kind: 'same' | 'prefix' | 'varies' | 'unknown'
  compared: number
  differing: number
  offset: number | null
}

export interface Report {
  verdict: Verdict
  input: InputComparison
  logprobs: (LogprobComparison & { verdict: Verdict; thresholds: LogprobThresholds }) | null
  sampling: (SamplingComparison & { verdict: Verdict; alpha: number }) | null
  /** Things worth knowing that are not the verdict: methods left out and why, changed model names. */
  notes: string[]
}

/** Compare the prompt tokens two snapshots state for the same prompts. */
export function compareInput(a: Snapshot, b: Snapshot): InputComparison {
  const deltas: number[] = []
  for (const method of ['logprobs', 'sampling'] as const) {
    const tokensA = a[method]?.promptTokens ?? []
    const tokensB = b[method]?.promptTokens ?? []
    for (let i = 0; i < Math.min(tokensA.length, tokensB.length); i++) {
      const countA = tokensA[i]
      const countB = tokensB[i]
      if (typeof countA === 'number' && typeof countB === 'number') deltas.push(countB - countA)
    }
  }
  const differing = deltas.filter(delta => delta !== 0).length
  const first = deltas[0]
  if (first === undefined) return { kind: 'unknown', compared: 0, differing: 0, offset: null }
  if (differing === 0) return { kind: 'same', compared: deltas.length, differing, offset: 0 }
  const constant = deltas.every(delta => delta === first)
  return { kind: constant ? 'prefix' : 'varies', compared: deltas.length, differing, offset: constant ? first : null }
}

function sameJson(a: unknown, b: unknown): boolean {
  return JSON.stringify(a) === JSON.stringify(b)
}

function names(counts: Record<string, number>): string {
  return Object.keys(counts).sort().join(', ') || 'none stated'
}

/** Compare two snapshots taken with the same probe set; throws when they were not. */
export function compareSnapshots(a: Snapshot, b: Snapshot, options: CompareOptions = {}): Report {
  if (a.probeSet.hash !== b.probeSet.hash) {
    throw new Error(`the snapshots answered different prompts (${a.probeSet.id} ${a.probeSet.hash} and ${b.probeSet.id} ${b.probeSet.hash}) and cannot be compared`)
  }
  const thresholds = options.thresholds ?? DEFAULT_THRESHOLDS
  const alpha = options.alpha ?? 0.001
  const notes: string[] = []

  let logprobs: Report['logprobs'] = null
  if (a.logprobs && b.logprobs) {
    if (!sameJson(a.logprobs.params, b.logprobs.params)) {
      notes.push('logprobs not compared: the snapshots were taken with different logprob settings')
    } else {
      const asks = (side: NonNullable<Snapshot['logprobs']>) => side.answers.map((answer, i) => [answer, side.repeats?.[i] ?? null])
      const comparison = compareLogprobAsks(asks(a.logprobs), asks(b.logprobs), thresholds)
      logprobs = { ...comparison, thresholds, verdict: comparison.agree === null ? 'inconclusive' : comparison.agree ? 'same' : 'different' }
      if (comparison.agree === null) notes.push(`logprobs inconclusive: ${comparison.compared} prompts answered by both, ${MIN_COMPARED_PROMPTS} needed`)
    }
  } else if (a.logprobs || b.logprobs) {
    notes.push('logprobs not compared: only one snapshot has them')
  }

  let sampling: Report['sampling'] = null
  if (a.sampling && b.sampling) {
    if (!sameJson(a.sampling.params, b.sampling.params)) {
      notes.push('sampled answers not compared: the snapshots were taken with different sampling settings')
    } else {
      const comparison = compareSamples(a.sampling.answers, b.sampling.answers, { permutations: options.permutations, seed: options.seed })
      sampling = { ...comparison, alpha, verdict: comparison.pValue === null ? 'inconclusive' : comparison.pValue <= alpha ? 'different' : 'same' }
      if (comparison.pValue === null) notes.push(`sampled answers inconclusive: no prompt has ${MIN_SAMPLES} samples on both sides`)
    }
  } else if (a.sampling || b.sampling) {
    notes.push('sampled answers not compared: only one snapshot has them')
  }

  if (!sameJson(Object.keys(a.reported.models).sort(), Object.keys(b.reported.models).sort())) {
    notes.push(`the responses state different model names: ${names(a.reported.models)} / ${names(b.reported.models)}`)
  }
  if (!sameJson(Object.keys(a.reported.systemFingerprints).sort(), Object.keys(b.reported.systemFingerprints).sort())) {
    notes.push(`the responses state different system fingerprints: ${names(a.reported.systemFingerprints)} / ${names(b.reported.systemFingerprints)}`)
  }
  const providersA = a.reported.providers ?? {}
  const providersB = b.reported.providers ?? {}
  if (!sameJson(Object.keys(providersA).sort(), Object.keys(providersB).sort())) {
    notes.push(`different upstream providers answered: ${names(providersA)} / ${names(providersB)}`)
  }
  for (const [side, providers] of [['A', providersA], ['B', providersB]] as const) {
    if (Object.keys(providers).length > 1) notes.push(`${side} was answered by several upstream providers (${names(providers)}): its fingerprint mixes them; pin one`)
  }
  if (!sameJson(a.endpoint.extraBody ?? {}, b.endpoint.extraBody ?? {})) {
    notes.push('the snapshots were taken with different extra request fields')
  }

  const verdicts = [logprobs?.verdict, sampling?.verdict]
  const verdict: Verdict = verdicts.includes('different') ? 'different' : verdicts.includes('same') ? 'same' : 'inconclusive'
  return { verdict, input: compareInput(a, b), logprobs, sampling, notes }
}

function describe(snapshot: Snapshot): string {
  const label = snapshot.label ? `${snapshot.label}: ` : ''
  return `${label}${snapshot.endpoint.model} at ${snapshot.endpoint.baseUrl}, ${snapshot.createdAt.slice(0, 16).replace('T', ' ')} UTC`
}

const fixed = (value: number | null, digits: number) => value === null ? 'n/a' : value.toFixed(digits)

/** The report as text for a terminal. */
export function formatReport(report: Report, a: Snapshot, b: Snapshot): string {
  const lines = [`A  ${describe(a)}`, `B  ${describe(b)}`, '']
  const headline = {
    different: {
      same: 'DIFFERENT: both sides read the same input and answer differently, so the model or how it is run differs.',
      prefix: 'DIFFERENT, but not like for like: one side read extra input, which may be all that changed.',
      varies: 'DIFFERENT: the two sides do not even tokenise the request alike. They are not the same model family.',
      unknown: 'DIFFERENT: A and B do not answer alike. Whether they read the same input is not known.',
    }[report.input.kind],
    same: report.logprobs?.verdict === 'same'
      ? 'SAME: the logprobs agree within the thresholds for identical weights.'
      : 'NO DIFFERENCE DETECTED at this number of samples (not proof that they are the same).',
    inconclusive: 'INCONCLUSIVE: the snapshots have too little in common to say.',
  }[report.verdict]
  const input = {
    same: `the same prompt tokens on all ${report.input.compared} prompts: neither side adds a system prompt or uses another template`,
    prefix: `B read ${Math.abs(report.input.offset ?? 0)} ${(report.input.offset ?? 0) > 0 ? 'more' : 'fewer'} prompt tokens than A on every one of ${report.input.compared} prompts: one side adds a system prompt or uses another chat template, so a difference in the answers cannot be put down to the model`,
    varies: `the prompt token counts differ on ${report.input.differing} of ${report.input.compared} prompts, by varying amounts: the two sides use different tokenizers or templates`,
    unknown: 'the endpoints did not both state prompt token counts, so a changed system prompt cannot be ruled out',
  }[report.input.kind]
  lines.push(headline, '', `Input: ${input}.`, '')
  if (report.logprobs) {
    const l = report.logprobs
    lines.push(
      `Logprobs (${l.verdict}): ${l.compared} prompts compared`,
      `  mean |Δlogprob| ${fixed(l.score, 3)}  (same weights: at most ${l.thresholds.maxScore})`,
      `  diverged prompts ${l.divergedFraction === null ? 'n/a' : `${Math.round(l.divergedFraction * 100)}%`}  (same weights: at most ${Math.round(l.thresholds.maxDiverged * 100)}%)`,
    )
  }
  if (report.sampling) {
    const s = report.sampling
    lines.push(
      `Sampled answers (${s.verdict === 'same' ? 'no difference detected' : s.verdict}): ${s.compared} prompts compared, ${s.informative} of them able to show a shift`,
      `  mean distance ${fixed(s.statistic, 3)}  (expected from one source at these sample sizes: ${fixed(s.expectedIfSame, 3)})`,
      `  p-value ${s.pValue === null ? 'n/a' : s.pValue < 0.0001 ? s.pValue.toExponential(1) : s.pValue.toFixed(4)}  (different at or below ${s.alpha})`,
    )
    const top = s.prompts.slice(0, 3).map(p => `#${p.prompt + 1} ${p.distance.toFixed(2)}`).join(', ')
    if (top) lines.push(`  largest per-prompt distances: ${top}`)
  }
  if (report.notes.length > 0) lines.push('', ...report.notes.map(note => `Note: ${note}`))
  return lines.join('\n')
}
