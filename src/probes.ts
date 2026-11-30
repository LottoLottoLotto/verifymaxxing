/**
 * The prompts a fingerprint is taken with. Two fingerprints can only be compared when they were taken
 * with the same prompts, so a set is fixed and named, and a snapshot records its hash.
 *
 * The built-in set is public: a provider that wanted to could recognise it and answer it from another
 * model. Keep your own set in a file (`--probes`) when that matters.
 */
import { createHash } from 'node:crypto'

export interface ProbeMessage {
  role: 'system' | 'user' | 'assistant'
  content: string
}

export interface ProbeSet {
  id: string
  /** Prompts answered once, greedily, with logprobs: long enough answers for small differences to show. */
  logprobs: ProbeMessage[][]
  /**
   * Prompts sampled many times. A good one has a short answer that a model gives in several ways and some
   * of them often: always the same answer shows only a swapped model, never the same answer twice shows
   * nothing.
   */
  sampling: ProbeMessage[][]
}

const user = (content: string): ProbeMessage[] => [{ role: 'user', content }]

export const BUILTIN_PROBES: ProbeSet = {
  id: 'verifymaxxing-v2',
  logprobs: [
    user('Explain in three sentences how a lighthouse helps ships at night.'),
    user('Write a short paragraph describing a rainy street market in the early morning.'),
    user('List four differences between a bicycle and a motorcycle, one per line.'),
    user('Describe step by step how to brew a cup of black tea.'),
    user('Summarise the plot of a story about a clockmaker who loses his favourite tool. Use three sentences.'),
    user('Explain why the sky looks red at sunset, in plain language.'),
    user('Write a polite two-sentence email declining a meeting on Thursday afternoon.'),
    user('What is 17 times 23? Show the working in two short steps.'),
    [
      { role: 'system', content: 'You are a concise assistant for a hardware shop.' },
      { role: 'user', content: 'Which is better for hanging a heavy mirror on a brick wall, a nail or a wall plug with a screw, and why?' },
    ],
    [
      { role: 'user', content: 'I am planning a small vegetable garden.' },
      { role: 'assistant', content: 'Good idea. How much sun does the spot get, and what would you like to grow?' },
      { role: 'user', content: 'About six hours of sun. Tomatoes and lettuce. What should I do first?' },
    ],
  ],
  // Chosen by measurement on Claude Opus 5.5, Inkling-2-Mini and Qwen3.8-27B (20 samples of 24 candidates
  // each). The first fourteen spread on all three: the chance that two samples agree was between 0.08 and
  // 0.82. Constrained questions ("name one colour", "flip a coin") were dropped: strong models answer them
  // the same way every time. The last two are such questions, kept because their one answer differs from
  // model to model ("lantern" on Opus 5.5, "river" on Opus 4.8), which shows a swapped model at once.
  sampling: [
    user('Invent a first name for a character in a novel. Reply with only the name.'),
    user('Invent a name for a small fishing village. Reply with only the name.'),
    user('Invent a name for a pet dragon. Reply with only the name.'),
    user('Invent a two-word name for a rock band. Reply with only the name.'),
    user('Invent a name for a coffee shop. Reply with only the name.'),
    user('Invent a surname for a detective in a crime novel. Reply with only the surname.'),
    user('Give a two-word title for a mystery novel. Reply with only the title.'),
    user('Name one city anywhere in the world. Reply with only its name.'),
    user('Pick a whole number from 1 to 50. Reply with only the number.'),
    user('Pick a whole number from 1 to 1000. Reply with only the number.'),
    user('Name a minor character from any well-known novel. Reply with only the name.'),
    user('Suggest a name for a black cat. Reply with only the name.'),
    user('Reply with a random three-letter string of lowercase letters and nothing else.'),
    user('Name a dish you might cook for dinner. Reply with only its name.'),
    user('Reply with one random English word and nothing else.'),
    user('Name one animal. Reply with only its name.'),
  ],
}

function isMessages(value: unknown): value is ProbeMessage[] {
  return Array.isArray(value) && value.length > 0 && value.every(m =>
    m && typeof m === 'object'
    && ['system', 'user', 'assistant'].includes((m as ProbeMessage).role)
    && typeof (m as ProbeMessage).content === 'string')
}

/** A probe set read from a file's JSON; throws with what is wrong when it is not one. */
export function parseProbeSet(json: unknown): ProbeSet {
  if (!json || typeof json !== 'object') throw new Error('a probe set is a JSON object with id, logprobs and sampling')
  const { id, logprobs, sampling } = json as Record<string, unknown>
  if (typeof id !== 'string' || id === '') throw new Error('probe set: "id" must be a non-empty string')
  for (const [name, list] of [['logprobs', logprobs], ['sampling', sampling]] as const) {
    if (!Array.isArray(list) || !list.every(isMessages)) {
      throw new Error(`probe set: "${name}" must be a list of prompts, each a non-empty list of {role, content} messages`)
    }
  }
  return { id, logprobs: logprobs as ProbeMessage[][], sampling: sampling as ProbeMessage[][] }
}

/** Identifies a set's content: snapshots with different hashes answered different prompts. */
export function probeSetHash(set: ProbeSet): string {
  return createHash('sha256').update(JSON.stringify([set.logprobs, set.sampling])).digest('hex').slice(0, 16)
}
