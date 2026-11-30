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
  /** Prompts sampled many times: one short answer with many acceptable values. */
  sampling: ProbeMessage[][]
}

const user = (content: string): ProbeMessage[] => [{ role: 'user', content }]

export const BUILTIN_PROBES: ProbeSet = {
  id: 'verifymaxxing-v1',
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
  sampling: [
    user('Reply with one random English word and nothing else.'),
    user('Pick a whole number from 1 to 50. Reply with only the number.'),
    user('Name one colour. Reply with only its name.'),
    user('Name one animal. Reply with only its name.'),
    user('Name one fruit. Reply with only its name.'),
    user('Name one city anywhere in the world. Reply with only its name.'),
    user('Invent a first name for a character in a novel. Reply with only the name.'),
    user('Name one musical instrument. Reply with only its name.'),
    user('Flip a coin. Reply with only "heads" or "tails".'),
    user('Roll a six-sided die. Reply with only the number.'),
    user('Reply with one random lowercase letter of the English alphabet and nothing else.'),
    user('Name one day of the week. Reply with only its name.'),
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
