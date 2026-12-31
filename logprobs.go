package verifymaxxing

import (
	"math"
	"strings"
)

// Comparing two endpoints by the token logprobs of their greedy answers to the same prompts.
//
// The same weights on the same kind of engine choose the same tokens and report nearly the same logprobs
// for them and their alternatives; another quantization shifts the logprobs and soon picks a different
// token; another model differs from the first tokens on.
//
// Measurements (greedy, first 32 tokens, top_logprobs 5), as mean |Δlogprob| and share of diverged prompts.
// Identical weights, which the thresholds must pass:
//   - the same server in the same cache state: 0 and 0%;
//   - Qwen3-0.6B Q8_0 on two machines: about 0.10 and 0%;
//   - Qwen3-4B Q4_K_M on llama.cpp, a prompt computed fresh against the same prompt from the prompt cache:
//     0.02 on CPU alone, 0.19 to 0.30 where batches ran on a GPU and single tokens on the CPU, 0% diverged;
//   - the same Q4_K_M file on a CPU-only server against a GPU-assisted one: 0.23 and 10%.
//
// Different weights, which they must catch:
//   - Qwen3-4B Q8_0 against Q4_K_M: 0.71 to 0.78 and 60%; Q4_K_M against Q2_K: 2.8 to 3.1 and 100%;
//   - Qwen3-0.6B Q8_0 against Q4_K_M: about 0.6 and 68%; against Q6_K: about 0.30 and 18%;
//   - another model: every prompt diverges.
//
// The default score threshold, 0.35, clears the noise measured for identical weights and is half the
// smallest difference between Q8_0 and Q4_K_M. A near-lossless step (Q8_0 to Q6_K) falls inside the noise
// of running one file on different backends and is not told apart. The thresholds are a starting point:
// compare two snapshots of an endpoint you trust to see its own noise.
const (
	// ComparedTokens is how many tokens of each answer are compared (the calibration's window).
	ComparedTokens = 32
	// TopLogprobs is how many alternatives are kept per token.
	TopLogprobs = 5
	// NearTieNats: a differing token is a near-tie when each side lists the other's choice within this
	// many nats of its own.
	NearTieNats = 0.5
	// MinComparedPrompts is how many prompts both sides must have answered with logprobs for a verdict.
	MinComparedPrompts = 3
	// MaxMissingLogprobs is how many logprob entries an answer may lack and still count (some engines drop
	// the entry of a whitespace token).
	MaxMissingLogprobs = 2
)

// Thresholds say how far apart logprob answers of the same weights may be.
type Thresholds struct {
	// MaxScore is the largest mean |Δlogprob| that still counts as the same weights.
	MaxScore float64 `json:"maxScore"`
	// MaxDiverged is the largest share of diverged prompts that still counts as the same weights.
	MaxDiverged float64 `json:"maxDiverged"`
}

// DefaultThresholds come from the measurements above.
var DefaultThresholds = Thresholds{MaxScore: 0.35, MaxDiverged: 0.25}

// TokenLogprob is a token and its logprob.
type TokenLogprob struct {
	Token   string  `json:"token"`
	Logprob float64 `json:"logprob"`
}

// AnswerToken is a chosen token with the alternatives the endpoint listed for it.
type AnswerToken struct {
	TokenLogprob
	Top []TokenLogprob `json:"top"`
}

// LogprobAnswer is one greedy answer: its first ComparedTokens tokens that are not whitespace only.
type LogprobAnswer struct {
	Tokens []AnswerToken `json:"tokens"`
}

func logprobEntry(raw any) (TokenLogprob, bool) {
	entry, _ := raw.(*Object)
	token, isString := entry.Get("token").(string)
	logprob, isNumber := entry.Get("logprob").(float64)
	return TokenLogprob{token, logprob}, isString && isNumber && !math.IsInf(logprob, 0)
}

func firstChoice(body *Object) *Object {
	choices, _ := body.Get("choices").([]any)
	if len(choices) == 0 {
		return nil
	}
	choice, _ := choices[0].(*Object)
	return choice
}

// parseLogprobAnswer reads the answer in an OpenAI-style chat completion (choices[0].logprobs.content),
// or nil when it has no usable logprobs: missing, empty, malformed, or more than MaxMissingLogprobs
// entries short of the completion tokens it reports. Whitespace-only tokens are left out, so an engine
// that drops one and an engine that does not still line up.
func parseLogprobAnswer(body *Object) *LogprobAnswer {
	logprobs, _ := firstChoice(body).Get("logprobs").(*Object)
	content, _ := logprobs.Get("content").([]any)
	if len(content) == 0 {
		return nil
	}
	usage, _ := body.Get("usage").(*Object)
	if generated, ok := usage.Get("completion_tokens").(float64); ok && float64(len(content)) < min(generated, ComparedTokens)-MaxMissingLogprobs {
		return nil
	}
	tokens := make([]AnswerToken, 0, min(len(content), ComparedTokens))
	for _, raw := range content {
		if len(tokens) == ComparedTokens {
			break
		}
		entry, ok := logprobEntry(raw)
		if !ok {
			return nil
		}
		if strings.TrimFunc(entry.Token, isSpace) == "" {
			continue
		}
		listed, _ := raw.(*Object).Get("top_logprobs").([]any)
		top := make([]TokenLogprob, 0, TopLogprobs)
		for _, raw := range listed {
			if len(top) == TopLogprobs {
				break
			}
			if alternative, ok := logprobEntry(raw); ok {
				top = append(top, alternative)
			}
		}
		tokens = append(tokens, AnswerToken{entry, top})
	}
	if len(tokens) == 0 {
		return nil
	}
	return &LogprobAnswer{tokens}
}

// AnswerComparison is how two answers to one prompt compare.
type AnswerComparison struct {
	// MeanDelta is the mean over the equal-token positions of the mean |Δlogprob| of the alternatives both
	// list (nil: none).
	MeanDelta *float64
	// Diverged: the first differing token is not a near-tie.
	Diverged bool
	// FirstDifference is the index of the first differing token (nil: the answers agree token for token).
	FirstDifference *int
}

// listed finds the first entry for token, the one that counts when a token is listed twice.
func listed(top []TokenLogprob, token string) (float64, bool) {
	for i := range top {
		if top[i].Token == token {
			return top[i].Logprob, true
		}
	}
	return 0, false
}

// average keeps a running mean.
type average struct {
	sum float64
	n   int
}

func (a *average) add(value float64) {
	a.sum += value
	a.n++
}

func (a *average) mean() *float64 {
	if a.n == 0 {
		return nil
	}
	return new(a.sum / float64(a.n))
}

// isControlToken recognises chat-template control tokens (<|message_model|>, <think>): some engines
// report them among an answer's tokens and others do not, for the same weights. They are left out of both
// sides, so the answers line up on their text.
func isControlToken(token string) bool {
	token = strings.TrimFunc(token, isSpace)
	if token == "<think>" || token == "</think>" {
		return true
	}
	return len(token) >= 4 && strings.HasPrefix(token, "<|") && strings.HasSuffix(token, "|>") &&
		!strings.ContainsAny(token[2:len(token)-2], "<>")
}

func textTokens(answer *LogprobAnswer) []AnswerToken {
	tokens := make([]AnswerToken, 0, len(answer.Tokens))
	for _, token := range answer.Tokens {
		if !isControlToken(token.Token) {
			tokens = append(tokens, token)
		}
	}
	return tokens
}

// CompareAnswers walks two answers token by token. While the tokens are equal, it takes the mean
// |Δlogprob| over the alternatives both list at that position. At the first differing token it stops: a
// near-tie when each side's chosen token is in the other's alternatives within NearTieNats of that side's
// own choice, otherwise diverged. One answer ending where the other goes on is not a divergence (the end
// of text has no logprobs).
func CompareAnswers(a, b *LogprobAnswer) AnswerComparison {
	tokensA, tokensB := textTokens(a), textTokens(b)
	var positions average
	length := min(len(tokensA), len(tokensB))
	for i := range length {
		ta, tb := &tokensA[i], &tokensB[i]
		if ta.Token != tb.Token {
			aChoiceInB, inB := listed(tb.Top, ta.Token)
			bChoiceInA, inA := listed(ta.Top, tb.Token)
			nearTie := inA && inB && math.Abs(tb.Logprob-aChoiceInB) <= NearTieNats && math.Abs(ta.Logprob-bChoiceInA) <= NearTieNats
			return AnswerComparison{positions.mean(), !nearTie, new(i)}
		}
		var deltas average
		for j, alternative := range ta.Top {
			if _, repeated := listed(ta.Top[:j], alternative.Token); repeated {
				continue
			}
			if other, ok := listed(tb.Top, alternative.Token); ok {
				deltas.add(math.Abs(alternative.Logprob - other))
			}
		}
		if delta := deltas.mean(); delta != nil {
			positions.add(*delta)
		}
	}
	comparison := AnswerComparison{MeanDelta: positions.mean()}
	if len(tokensA) != len(tokensB) {
		comparison.FirstDifference = &length
	}
	return comparison
}

// LogprobComparison is how two sides' logprob answers compare over all prompts.
type LogprobComparison struct {
	// Compared is how many prompts both sides answered with logprobs.
	Compared int `json:"compared"`
	// Score is the mean of the per-prompt mean deltas (nil: none).
	Score *float64 `json:"score"`
	// DivergedFraction is diverged prompts / compared prompts (nil: none compared).
	DivergedFraction *float64 `json:"divergedFraction"`
	// Agree: within both thresholds; nil when fewer than MinComparedPrompts were compared.
	Agree *bool `json:"agree"`
	// diverged is the number of diverged prompts.
	diverged int
}

// PromptAsks are one prompt's answers from one side: every time it was asked (nil: that ask gave no
// usable answer).
type PromptAsks []*LogprobAnswer

// closer picks the closer of two comparisons: not diverged before diverged, then the smaller mean delta.
func closer(x, y AnswerComparison) AnswerComparison {
	if x.Diverged != y.Diverged {
		if x.Diverged {
			return y
		}
		return x
	}
	if x.MeanDelta == nil && y.MeanDelta != nil || x.MeanDelta != nil && y.MeanDelta != nil && *x.MeanDelta > *y.MeanDelta {
		return y
	}
	return x
}

// CompareLogprobAsks compares two sides' answers to the same prompts, in the same order. a[i] and b[i] are
// the asks of prompt i on each side; a prompt is compared on the pair of asks that agree best.
//
// Why more than one ask: an engine with a prompt cache does not compute a prompt it has seen before
// exactly as it computes a new one (see the measurements at the top: up to 0.30 on one llama.cpp setup,
// and exactly 0 between two fresh or two cached evaluations). Asking twice puts a cached answer on each
// side, so identical weights on one setup always have a pair in the same state; different weights differ
// in every pair.
func CompareLogprobAsks(a, b []PromptAsks, thresholds Thresholds) LogprobComparison {
	var deltas average
	var result LogprobComparison
	for i := range min(len(a), len(b)) {
		var best *AnswerComparison
		for _, answerA := range a[i] {
			for _, answerB := range b[i] {
				if answerA == nil || answerB == nil {
					continue
				}
				comparison := CompareAnswers(answerA, answerB)
				if best != nil {
					comparison = closer(*best, comparison)
				}
				best = &comparison
			}
		}
		if best == nil {
			continue
		}
		result.Compared++
		if best.MeanDelta != nil {
			deltas.add(*best.MeanDelta)
		}
		if best.Diverged {
			result.diverged++
		}
	}
	result.Score = deltas.mean()
	if result.Compared > 0 {
		result.DivergedFraction = new(float64(result.diverged) / float64(result.Compared))
	}
	if result.Compared >= MinComparedPrompts {
		result.Agree = new(*result.DivergedFraction <= thresholds.MaxDiverged && (result.Score == nil || *result.Score <= thresholds.MaxScore))
	}
	return result
}
