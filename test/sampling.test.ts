import assert from 'node:assert/strict'
import test from 'node:test'
import { compareSamples, MIN_SAMPLES, normalizeAnswer, seededRandom, totalVariation } from '../src/sampling.js'

/** `n` draws from the categories with the given weights. */
function draw(random: () => number, weights: Record<string, number>, n: number): string[] {
  const entries = Object.entries(weights)
  const total = entries.reduce((sum, [, w]) => sum + w, 0)
  return Array.from({ length: n }, () => {
    let at = random() * total
    for (const [answer, weight] of entries) {
      at -= weight
      if (at < 0) return answer
    }
    return entries.at(-1)![0]
  })
}

const COLOURS = { blue: 5, red: 3, green: 2, teal: 1 }
const SHIFTED = { blue: 2, red: 3, green: 2, teal: 4 }

test('answers that differ only in dressing are one answer', () => {
  assert.equal(normalizeAnswer('  **Blue.**\n'), 'blue')
  assert.equal(normalizeAnswer('"Blue"'), 'blue')
  assert.equal(normalizeAnswer('\n\nBlue\nIt is a calm colour.'), 'blue')
  assert.equal(normalizeAnswer('New   York!'), 'new york')
  assert.equal(normalizeAnswer(''), '')
  assert.notEqual(normalizeAnswer('blue'), normalizeAnswer('light blue'))
})

test('total variation runs from equal to disjoint', () => {
  assert.equal(totalVariation(['a', 'b'], ['b', 'a']), 0)
  assert.equal(totalVariation(['a', 'a'], ['b', 'b']), 1)
  assert.equal(totalVariation(['a', 'a', 'b', 'b'], ['a', 'a', 'a', 'a']), 0.5)
  assert.equal(totalVariation(['a', 'b'], ['a', 'a', 'b', 'b']), 0, 'sample sizes may differ')
})

test('two sets from one source show no difference; a shifted source does', () => {
  const random = seededRandom(7)
  const a = Array.from({ length: 8 }, () => draw(random, COLOURS, 40))
  const same = compareSamples(a, Array.from({ length: 8 }, () => draw(random, COLOURS, 40)))
  assert.equal(same.compared, 8)
  assert.ok(same.pValue! > 0.01, `p ${same.pValue}`)
  assert.ok(Math.abs(same.statistic! - same.expectedIfSame!) < 0.05)

  const shifted = compareSamples(a, Array.from({ length: 8 }, () => draw(random, SHIFTED, 40)))
  assert.ok(shifted.pValue! <= 0.001, `p ${shifted.pValue}`)
  assert.ok(shifted.statistic! > shifted.expectedIfSame! + 0.1)
  assert.ok(shifted.prompts[0]!.distance >= shifted.prompts.at(-1)!.distance, 'largest distance first')
})

test('identical sources are rarely called different', () => {
  // The p-value of a valid test is at or below 0.05 in about 5% of comparisons of one source with itself.
  const random = seededRandom(11)
  const runs = 300
  let flagged = 0
  for (let run = 0; run < runs; run++) {
    const a = Array.from({ length: 4 }, () => draw(random, COLOURS, 25))
    const b = Array.from({ length: 4 }, () => draw(random, COLOURS, 25))
    if (compareSamples(a, b, { permutations: 200, seed: run + 1 }).pValue! <= 0.05) flagged++
  }
  assert.ok(flagged / runs < 0.09, `${flagged} of ${runs} flagged`)
  assert.ok(flagged / runs > 0.01, `${flagged} of ${runs} flagged: the test should not be blind either`)
})

test('the same files always give the same p-value', () => {
  const random = seededRandom(3)
  const a = [draw(random, COLOURS, 30)]
  const b = [draw(random, SHIFTED, 30)]
  assert.equal(compareSamples(a, b).pValue, compareSamples(a, b).pValue)
})

test('prompts with too few samples on either side are left out', () => {
  const random = seededRandom(5)
  const enough = draw(random, COLOURS, MIN_SAMPLES)
  const few = draw(random, COLOURS, MIN_SAMPLES - 1)
  const comparison = compareSamples([enough, enough, few], [enough, few, enough])
  assert.equal(comparison.compared, 1)
  assert.deepEqual(comparison.prompts.map(p => p.prompt), [0])
  assert.deepEqual(compareSamples([few], [few]), { compared: 0, informative: 0, statistic: null, expectedIfSame: null, pValue: null, prompts: [] })
})

test('only prompts whose answers repeat and vary can show a shift', () => {
  const always = (answer: string) => Array.from({ length: 12 }, () => answer)
  const unique = (prefix: string) => Array.from({ length: 12 }, (_, i) => `${prefix}${i}`)
  const mixed = [...always('tokyo').slice(0, 8), ...always('kyoto').slice(0, 4)]
  // Always the same answer on both sides; never the same answer twice; a swapped model; a real spread.
  const comparison = compareSamples(
    [always('blue'), unique('a'), always('lantern'), mixed],
    [always('blue'), unique('b'), always('river'), mixed],
  )
  assert.equal(comparison.compared, 4)
  assert.equal(comparison.informative, 2)
})
