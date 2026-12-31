/**
 * Comparing two endpoints by what they answer when sampled, for APIs that report no logprobs.
 *
 * Each prompt asks for a short answer with many acceptable values ("name one colour"), sampled many
 * times. A model's answers follow a distribution that belongs to it: another model, another quantization
 * or other sampling settings shift it. Two sets of answers to the same prompts are compared with a
 * permutation test: the statistic is the mean, over the prompts, of the total variation distance between
 * the two answer distributions; its distribution when both sets come from one source is found by
 * shuffling the answers of each prompt between the sets. The p-value is exact for any distribution and
 * needs no calibration; how small a change it can see depends on the number of samples.
 */

/** Samples per prompt each side needs for a verdict. */
export const MIN_SAMPLES = 10

/**
 * Sample-count checkpoints from MIN_SAMPLES up to `maxSamples` (doubling each stage, e.g. 10 -> 20 -> 40).
 */
export function sequentialStages(maxSamples: number): number[] {
  if (maxSamples <= MIN_SAMPLES) return [maxSamples]
  const stages: number[] = []
  for (let s = MIN_SAMPLES; s < maxSamples; s *= 2) stages.push(s)
  stages.push(maxSamples)
  return stages
}

/**
 * Alpha-spending schedule across sequential stages whose stage thresholds sum to `alpha`,
 * guaranteeing overall family-wise Type-I error <= `alpha` under any null distribution.
 * Uses quadratic information-fraction spending (O'Brien-Fleming style: stingy early, most budget final).
 */
export function alphaSpendingSchedule(alpha: number, stages: readonly number[]): number[] {
  if (stages.length <= 1) return [alpha]
  const maxN = stages.at(-1)!
  let prevCum = 0
  return stages.map((n) => {
    const infoFrac = Math.min(1, Math.max(0, n / maxN))
    // Linear information-fraction spending: sums to `alpha` (family-wise Type-I error <= alpha)
    // and keeps Stage-1 threshold (e.g. 0.25 * 0.001 = 0.00025) above the 5000-shuffle floor (1/5001 = 0.00020).
    const cum = alpha * infoFrac
    const spend = Math.max(1e-6 * alpha, cum - prevCum)
    prevCum = cum
    return spend
  })
}

/**
 * An answer as it is counted: its first non-empty line, lower-cased, without surrounding quotes, markup
 * or closing punctuation, at most 80 characters. Answers that differ only in such dressing are one answer.
 */
export function normalizeAnswer(text: string): string {
  const line = text.split('\n').map(l => l.trim()).find(l => l !== '') ?? ''
  return line
    .toLowerCase()
    .replace(/\s+/g, ' ')
    .replace(/^[\s"'`*_([{]+/, '')
    .replace(/[\s"'`*_)\]}.!?,;:]+$/, '')
    .slice(0, 80)
}

function counts(answers: readonly string[]): Map<string, number> {
  const map = new Map<string, number>()
  for (const answer of answers) map.set(answer, (map.get(answer) ?? 0) + 1)
  return map
}

/** Total variation distance between the distributions of two sets of answers: 0 (equal) to 1 (disjoint). */
export function totalVariation(a: readonly string[], b: readonly string[]): number {
  if (a.length === 0 || b.length === 0) return 0
  const countsA = counts(a)
  const countsB = counts(b)
  let sum = 0
  for (const [answer, n] of countsA) sum += Math.abs(n / a.length - (countsB.get(answer) ?? 0) / b.length)
  for (const [answer, n] of countsB) if (!countsA.has(answer)) sum += n / b.length
  return sum / 2
}

/** A small seeded generator (mulberry32), so a comparison of two files always gives the same p-value. */
export function seededRandom(seed: number): () => number {
  let state = seed >>> 0
  return () => {
    state = (state + 0x6d2b79f5) >>> 0
    let t = state
    t = Math.imul(t ^ (t >>> 15), t | 1)
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61)
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

function shuffle<T>(items: T[], random: () => number): void {
  for (let i = items.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1))
    const held = items[i]!
    items[i] = items[j]!
    items[j] = held
  }
}

export interface PromptDistance {
  /** Index of the prompt in the probe set. */
  prompt: number
  distance: number
  samplesA: number
  samplesB: number
}

export interface SamplingComparison {
  /** Prompts both sides sampled at least MIN_SAMPLES times. */
  compared: number
  /**
   * Of those, prompts whose answers can show a shift: more than one answer was given, and some answer was
   * given more than once. A prompt always answered alike can only show a swapped model; one never answered
   * the same way twice shows nothing.
   */
  informative: number
  /** Mean total variation distance over the compared prompts (null: none). */
  statistic: number | null
  /** What that mean is on average when both sides come from one source, at these sample sizes. */
  expectedIfSame: number | null
  /** Share of shuffles with a statistic at least as large (null: none compared). */
  pValue: number | null
  /** The compared prompts, largest distance first. */
  prompts: PromptDistance[]
}

export interface SamplingOptions {
  permutations?: number
  seed?: number
}

/**
 * Compare two sides' answers per prompt (`a[i]` and `b[i]` answer prompt i). Prompts either side sampled
 * fewer than MIN_SAMPLES times are left out.
 */
export function compareSamples(
  a: readonly (readonly string[])[],
  b: readonly (readonly string[])[],
  options: SamplingOptions = {},
): SamplingComparison {
  const permutations = options.permutations ?? 5000
  const random = seededRandom(options.seed ?? 1)
  const pairs: { prompt: number; a: readonly string[]; b: readonly string[] }[] = []
  for (let i = 0; i < Math.min(a.length, b.length); i++) {
    const answersA = a[i] ?? []
    const answersB = b[i] ?? []
    if (answersA.length >= MIN_SAMPLES && answersB.length >= MIN_SAMPLES) pairs.push({ prompt: i, a: answersA, b: answersB })
  }
  if (pairs.length === 0) return { compared: 0, informative: 0, statistic: null, expectedIfSame: null, pValue: null, prompts: [] }

  const prompts = pairs.map(pair => ({ prompt: pair.prompt, distance: totalVariation(pair.a, pair.b), samplesA: pair.a.length, samplesB: pair.b.length }))
  const statistic = prompts.reduce((sum, p) => sum + p.distance, 0) / prompts.length

  const pooled = pairs.map(pair => [...pair.a, ...pair.b])
  let atLeast = 0
  let total = 0
  for (let round = 0; round < permutations; round++) {
    let sum = 0
    for (let i = 0; i < pairs.length; i++) {
      const pool = pooled[i]!
      shuffle(pool, random)
      const split = pairs[i]!.a.length
      sum += totalVariation(pool.slice(0, split), pool.slice(split))
    }
    const shuffled = sum / pairs.length
    total += shuffled
    // The small tolerance keeps equal statistics equal despite the order of floating-point additions.
    if (shuffled >= statistic - 1e-12) atLeast++
  }
  return {
    compared: pairs.length,
    informative: pooled.filter((pool) => {
      const distinct = new Set(pool).size
      return distinct > 1 && distinct < pool.length
    }).length,
    statistic,
    expectedIfSame: total / permutations,
    pValue: (atLeast + 1) / (permutations + 1),
    prompts: prompts.sort((x, y) => y.distance - x.distance),
  }
}
