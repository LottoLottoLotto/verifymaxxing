import assert from 'node:assert/strict'
import test from 'node:test'
import { compareAnswers, compareLogprobAnswers, COMPARED_TOKENS, parseLogprobAnswer, type LogprobAnswer } from '../src/logprobs.js'

/** An answer of `words`, each chosen at `logprob` with one alternative 1 nat below; `shift` moves every logprob. */
function answer(words: readonly string[], shift = 0, logprob = -0.2): LogprobAnswer {
  return {
    tokens: words.map(token => ({
      token,
      logprob: logprob + shift,
      top: [{ token, logprob: logprob + shift }, { token: `${token}~`, logprob: logprob - 1 + shift }],
    })),
  }
}

const WORDS = ['The', ' light', ' turns', ' so', ' ships', ' can', ' see', ' it']

test('identical answers score zero and agree', () => {
  const answers = [answer(WORDS), answer(WORDS), answer(WORDS)]
  assert.deepEqual(compareLogprobAnswers(answers, answers), { compared: 3, score: 0, divergedFraction: 0, agree: true })
})

test('the score is the mean logprob shift, judged against the threshold', () => {
  const base = [answer(WORDS), answer(WORDS), answer(WORDS)]
  const near = compareLogprobAnswers(base, base.map(() => answer(WORDS, 0.1)))
  assert.ok(Math.abs(near.score! - 0.1) < 1e-9)
  assert.equal(near.agree, true, 'the shift of the same file on another machine')
  assert.equal(compareLogprobAnswers(base, base.map(() => answer(WORDS, 0.25))).agree, true, 'the same file on another backend')

  const far = compareLogprobAnswers(base, base.map(() => answer(WORDS, 0.7)))
  assert.ok(Math.abs(far.score! - 0.7) < 1e-9)
  assert.equal(far.divergedFraction, 0)
  assert.equal(far.agree, false, 'the shift of Q8 to Q4, even with the same tokens')
})

test('a different token is a divergence unless both sides had it as a near-tie', () => {
  const a: LogprobAnswer = { tokens: [{ token: 'cat', logprob: -0.6, top: [{ token: 'cat', logprob: -0.6 }, { token: 'dog', logprob: -0.8 }] }] }
  const tie: LogprobAnswer = { tokens: [{ token: 'dog', logprob: -0.6, top: [{ token: 'dog', logprob: -0.6 }, { token: 'cat', logprob: -0.9 }] }] }
  const other: LogprobAnswer = { tokens: [{ token: 'dog', logprob: -0.1, top: [{ token: 'dog', logprob: -0.1 }, { token: 'cat', logprob: -3 }] }] }
  const unlisted: LogprobAnswer = { tokens: [{ token: 'eel', logprob: -0.1, top: [{ token: 'eel', logprob: -0.1 }] }] }
  assert.deepEqual(compareAnswers(a, tie), { meanDelta: null, diverged: false, firstDifference: 0 })
  assert.equal(compareAnswers(a, other).diverged, true, 'the other side was sure of another token')
  assert.equal(compareAnswers(a, unlisted).diverged, true, 'a token the first side did not consider')
})

test('too many diverged prompts fail even when the shared tokens agree', () => {
  const base = [answer(WORDS), answer(WORDS), answer(WORDS), answer(WORDS)]
  const changed = [answer(WORDS), answer(WORDS), answer(['A', ' beam']), answer(['A', ' beam'])]
  const comparison = compareLogprobAnswers(base, changed)
  assert.equal(comparison.divergedFraction, 0.5)
  assert.equal(comparison.agree, false)
})

test('an answer that ends early is not a divergence', () => {
  assert.deepEqual(compareAnswers(answer(WORDS), answer(WORDS.slice(0, 3))), { meanDelta: 0, diverged: false, firstDifference: 3 })
})

test('fewer than three prompts answered by both gives no verdict', () => {
  const comparison = compareLogprobAnswers([answer(WORDS), null, answer(WORDS), answer(WORDS)], [answer(WORDS), answer(WORDS), null, answer(WORDS)])
  assert.equal(comparison.compared, 2)
  assert.equal(comparison.agree, null)
})

test('parsing keeps the first non-whitespace tokens and refuses logprobs cut short', () => {
  const entry = (token: string) => ({ token, logprob: -0.5, top_logprobs: [{ token, logprob: -0.5 }, { token: 'x', logprob: -2 }] })
  const body = (tokens: string[], completionTokens: number) => ({
    choices: [{ logprobs: { content: tokens.map(entry) } }],
    usage: { completion_tokens: completionTokens },
  })
  assert.deepEqual(parseLogprobAnswer(body(['\n', 'Hi', ' ', ' there'], 4))!.tokens.map(t => t.token), ['Hi', ' there'])
  assert.equal(parseLogprobAnswer(body(Array.from({ length: 50 }, (_, i) => `t${i}`), 50))!.tokens.length, COMPARED_TOKENS)
  assert.equal(parseLogprobAnswer(body(['a', 'b', 'c'], 20)), null, '3 entries for 20 generated tokens')
  assert.equal(parseLogprobAnswer({ choices: [{ logprobs: null }] }), null)
  assert.equal(parseLogprobAnswer({ choices: [{ logprobs: { content: [{ token: 'a', logprob: 'high' }] } }] }), null, 'malformed entry')
})

test('control tokens one engine reports and another hides do not misalign the answers', () => {
  // Seen live: one engine starts every answer with its chat-template tokens, another serves the same
  // model without them, and every prompt looked diverged from the first token.
  const control = (token: string) => ({ token, logprob: 0, top: [{ token, logprob: 0 }] })
  const plain = answer(WORDS)
  const withControl: LogprobAnswer = { tokens: [control('<|message_model|>'), control('<|content_thinking|>'), ...answer(WORDS, 0.1).tokens] }
  const comparison = compareAnswers(plain, withControl)
  assert.equal(comparison.diverged, false)
  assert.equal(comparison.firstDifference, null)
  assert.ok(Math.abs(comparison.meanDelta! - 0.1) < 1e-9)
  assert.equal(compareAnswers(answer(['<think>', ...WORDS]), plain).firstDifference, null)
  assert.equal(compareAnswers(answer(['<b>', ...WORDS]), plain).diverged, true, 'markup in the text is text')
})
