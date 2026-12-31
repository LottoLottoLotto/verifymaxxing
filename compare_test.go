package verifymaxxing

import (
	"math"
	"slices"
	"strconv"
	"testing"
)

// words answers with the given tokens, each at logprob -0.2 with one alternative 1 nat below; shift moves
// every logprob.
func words(shift float64, tokens ...string) *LogprobAnswer {
	answer := &LogprobAnswer{}
	for _, token := range tokens {
		chosen := TokenLogprob{token, -0.2 + shift}
		answer.Tokens = append(answer.Tokens, AnswerToken{chosen, []TokenLogprob{chosen, {token + "~", -1.2 + shift}}})
	}
	return answer
}

var lighthouse = []string{"The", " light", " turns", " so", " ships", " can", " see", " it"}

func asks(answers ...*LogprobAnswer) []PromptAsks {
	list := make([]PromptAsks, len(answers))
	for i, answer := range answers {
		list[i] = PromptAsks{answer}
	}
	return list
}

func TestLogprobScoreIsJudgedAgainstTheThreshold(t *testing.T) {
	base := asks(words(0, lighthouse...), words(0, lighthouse...), words(0, lighthouse...))
	for _, c := range []struct {
		shift float64
		agree bool
	}{
		{0, true},
		{0.1, true},  // the same file on another machine
		{0.25, true}, // the same file on another backend
		{0.7, false}, // Q8 against Q4, even with the same tokens
	} {
		other := words(c.shift, lighthouse...)
		got := CompareLogprobAsks(base, asks(other, other, other), DefaultThresholds)
		if math.Abs(*got.Score-c.shift) > 1e-9 || *got.DivergedFraction != 0 || *got.Agree != c.agree {
			t.Errorf("shift %v: %s", c.shift, text(got))
		}
	}
}

func TestDifferentTokenDivergesUnlessNearTie(t *testing.T) {
	chose := func(token string, logprob float64, other string, otherLogprob float64) *LogprobAnswer {
		return &LogprobAnswer{[]AnswerToken{{TokenLogprob{token, logprob}, []TokenLogprob{{token, logprob}, {other, otherLogprob}}}}}
	}
	cat := chose("cat", -0.6, "dog", -0.8)
	for name, c := range map[string]struct {
		other    *LogprobAnswer
		diverged bool
	}{
		"near-tie on both sides":          {chose("dog", -0.6, "cat", -0.9), false},
		"the other side was sure":         {chose("dog", -0.1, "cat", -3), true},
		"just past the near-tie limit":    {chose("dog", -0.5, "cat", -1.01), true},
		"a token the first did not list":  {chose("eel", -0.1, "cat", -0.2), true},
		"the other side does not list it": {chose("dog", -0.6, "eel", -0.9), true},
	} {
		got := CompareAnswers(cat, c.other)
		if got.Diverged != c.diverged || *got.FirstDifference != 0 || got.MeanDelta != nil {
			t.Errorf("%s: %+v", name, got)
		}
	}
}

func TestDivergedPromptsFailEvenWhenSharedTokensAgree(t *testing.T) {
	same, other := words(0, lighthouse...), words(0, "A", " beam")
	got := CompareLogprobAsks(asks(same, same, same, same), asks(same, same, other, other), DefaultThresholds)
	if *got.DivergedFraction != 0.5 || *got.Agree {
		t.Errorf("got %s", text(got))
	}
}

func TestAnswerThatEndsEarlyIsNoDivergence(t *testing.T) {
	got := CompareAnswers(words(0, lighthouse...), words(0, lighthouse[:3]...))
	if got.Diverged || *got.MeanDelta != 0 || *got.FirstDifference != 3 {
		t.Errorf("got %+v", got)
	}
}

func TestTooFewSharedPromptsGiveNoVerdict(t *testing.T) {
	x := words(0, lighthouse...)
	if got := CompareLogprobAsks(asks(x, nil, x, x), asks(x, x, nil, x), DefaultThresholds); got.Compared != 2 || got.Agree != nil {
		t.Errorf("got %s", text(got))
	}
}

// Seen live: one engine starts every answer with its chat-template tokens, another serves the same model
// without them, and every prompt looked diverged from the first token.
func TestControlTokensDoNotMisalign(t *testing.T) {
	plain := words(0, lighthouse...)
	for _, control := range []string{"<|message_model|>", "<think>", "\n</think>\n"} {
		got := CompareAnswers(words(0, append([]string{control}, lighthouse...)...), plain)
		if got.Diverged || got.FirstDifference != nil || *got.MeanDelta != 0 {
			t.Errorf("%q: %+v", control, got)
		}
	}
	if !CompareAnswers(words(0, append([]string{"<b>"}, lighthouse...)...), plain).Diverged {
		t.Error("markup in the text is text")
	}
}

// draw takes n answers with the given weights.
func draw(r *random, weights []weighted, n int) []string {
	answers := make([]string, n)
	for i := range answers {
		answers[i] = pick(r, weights)
	}
	return answers
}

type weighted struct {
	answer string
	weight float64
}

func pick(r *random, weights []weighted) string {
	total := 0.0
	for _, w := range weights {
		total += w.weight
	}
	at := r.next() * total
	for _, w := range weights {
		if at -= w.weight; at < 0 {
			return w.answer
		}
	}
	return weights[len(weights)-1].answer
}

var (
	colours = []weighted{{"blue", 5}, {"red", 3}, {"green", 2}}
	shifted = []weighted{{"blue", 2}, {"red", 3}, {"green", 2}, {"teal", 4}}
)

func TestIdenticalSourcesAreRarelyCalledDifferent(t *testing.T) {
	// The p-value of a valid test is at or below 0.05 in about 5% of comparisons of one source with itself.
	r := random(11)
	const runs = 300
	flagged := 0
	for run := range uint32(runs) {
		var a, b [][]string
		for range 4 {
			a, b = append(a, draw(&r, colours, 25)), append(b, draw(&r, colours, 25))
		}
		if *CompareSamples(a, b, 200, run+1).PValue <= 0.05 {
			flagged++
		}
	}
	if share := float64(flagged) / runs; share >= 0.09 || share <= 0.01 {
		t.Errorf("%d of %d flagged", flagged, runs)
	}
}

func TestPromptsWithTooFewSamplesAreLeftOut(t *testing.T) {
	r := random(5)
	enough, few := draw(&r, colours, MinSamples), draw(&r, colours, MinSamples-1)
	if got := CompareSamples([][]string{few, enough, enough}, [][]string{enough, enough, few}, 0, 1); got.Compared != 1 || got.Prompts[0].Prompt != 1 {
		t.Errorf("got %s", text(got))
	}
	if got := CompareSamples([][]string{few}, [][]string{few}, 0, 1); got.Compared != 0 || got.PValue != nil {
		t.Errorf("got %s", text(got))
	}
}

func TestOnlyRepeatingAndVaryingAnswersAreInformative(t *testing.T) {
	always := func(answer string) []string { return slices.Repeat([]string{answer}, 12) }
	unique := func(prefix string) []string {
		answers := make([]string, 12)
		for i := range answers {
			answers[i] = prefix + strconv.Itoa(i)
		}
		return answers
	}
	mixed := append(always("tokyo")[:8], always("kyoto")[:4]...)
	// Always the same answer on both sides; never the same answer twice; a swapped model; a real spread.
	got := CompareSamples(
		[][]string{always("blue"), unique("a"), always("lantern"), mixed},
		[][]string{always("blue"), unique("b"), always("river"), mixed}, 0, 1)
	if got.Compared != 4 || got.Informative != 2 {
		t.Errorf("got %s", text(got))
	}
}

func BenchmarkCompareSamples(b *testing.B) {
	r := random(1)
	var x, y [][]string
	for range 16 {
		x, y = append(x, draw(&r, colours, 40)), append(y, draw(&r, shifted, 40))
	}
	b.ReportAllocs()
	for b.Loop() {
		CompareSamples(x, y, 0, 1)
	}
}
