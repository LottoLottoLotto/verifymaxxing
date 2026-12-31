package verifymaxxing

import (
	"math"
	"slices"
	"strings"
	"unicode"
)

// Comparing two endpoints by what they answer when sampled, for APIs that report no logprobs.
//
// Each prompt asks for a short answer with many acceptable values ("name one colour"), sampled many
// times. A model's answers follow a distribution that belongs to it: another model, another quantization
// or other sampling settings shift it. Two sets of answers to the same prompts are compared with a
// permutation test: the statistic is the mean, over the prompts, of the total variation distance between
// the two answer distributions; its distribution when both sets come from one source is found by
// shuffling the answers of each prompt between the sets. The p-value is exact for any distribution and
// needs no calibration; how small a change it can see depends on the number of samples.

const (
	// MinSamples is how many samples per prompt each side needs for a verdict.
	MinSamples = 10
	// DefaultPermutations is how many shuffles a comparison makes.
	DefaultPermutations = 5000
)

// SequentialStages gives the sample-count checkpoints from MinSamples up to maxSamples, doubling each
// stage (10, 20, 40).
func SequentialStages(maxSamples int) []int {
	var stages []int
	for s := MinSamples; s < maxSamples; s *= 2 {
		stages = append(stages, s)
	}
	return append(stages, maxSamples)
}

// AlphaSpendingSchedule splits alpha over sequential stages, in proportion to the samples each adds. The
// stage thresholds sum to alpha, so the overall false-alarm rate stays at or below alpha whatever the
// answers' distribution. The first stage's threshold (0.25 * 0.001 for 10 of 40 samples) stays above the
// smallest p-value 5000 shuffles can give (1/5001).
func AlphaSpendingSchedule(alpha float64, stages []int) []float64 {
	if len(stages) <= 1 {
		return []float64{alpha}
	}
	last := float64(stages[len(stages)-1])
	spent := 0.0
	schedule := make([]float64, len(stages))
	for i, n := range stages {
		cumulative := float64(alpha * min(1, max(0, float64(n)/last)))
		schedule[i] = max(float64(1e-6*alpha), cumulative-spent)
		spent = cumulative
	}
	return schedule
}

// NormalizeAnswer gives an answer as it is counted: its first non-empty line, lower-cased, without
// surrounding quotes, markup or closing punctuation, at most 80 characters. Answers that differ only in
// such dressing are one answer.
func NormalizeAnswer(text string) string {
	line := ""
	for l := range strings.SplitSeq(text, "\n") {
		if line = strings.TrimFunc(l, isSpace); line != "" {
			break
		}
	}
	line = strings.Join(strings.FieldsFunc(lower(line), isSpace), " ")
	line = strings.TrimLeft(line, " \"'`*_([{")
	line = strings.TrimRight(line, " \"'`*_)]}.!?,;:")
	return truncate(line, 80)
}

// lower is JavaScript's toLowerCase: strings.ToLower plus the two rules of Unicode's full case mapping
// that it leaves out, the dotted capital I and the final sigma.
func lower(s string) string {
	if !strings.ContainsAny(s, "İΣ") {
		return strings.ToLower(s)
	}
	runes := []rune(s)
	var b strings.Builder
	for i, r := range runes {
		switch {
		case r == 'İ':
			b.WriteString("i\u0307")
		case r == 'Σ' && besideCased(runes[:i], true) && !besideCased(runes[i+1:], false):
			b.WriteRune('ς')
		default:
			b.WriteRune(unicode.ToLower(r))
		}
	}
	return b.String()
}

// besideCased reports whether the nearest rune that is not case-ignorable is a letter with case.
func besideCased(runes []rune, fromEnd bool) bool {
	for i := range runes {
		r := runes[i]
		if fromEnd {
			r = runes[len(runes)-1-i]
		}
		if strings.ContainsRune("'.:^`\u00a8\u00ad\u00af\u00b4\u00b7\u00b8\u0387\u055f\u05f4\u2018\u2019\u2024\u2027\ufe13\ufe52\ufe55\uff07\uff0e\uff1a", r) ||
			unicode.In(r, unicode.Mn, unicode.Me, unicode.Cf, unicode.Lm, unicode.Sk) {
			continue
		}
		return unicode.In(r, unicode.Lu, unicode.Ll, unicode.Lt, unicode.Other_Lowercase, unicode.Other_Uppercase)
	}
	return false
}

// distances computes total variation distances between answers given as small integers, without
// allocating. The terms are added in the order the answers first appear, so a comparison gives the same
// floating-point sum every time.
type distances struct {
	a, b  []int32 // how often each answer occurs on either side; all zero between calls
	order []int32
}

func newDistances(distinct int) *distances {
	return &distances{make([]int32, distinct), make([]int32, distinct), make([]int32, 0, distinct)}
}

func (d *distances) between(a, b []int32) float64 {
	order := d.order[:0]
	for _, id := range a {
		if d.a[id] == 0 {
			order = append(order, id)
		}
		d.a[id]++
	}
	for _, id := range b {
		if d.a[id] == 0 && d.b[id] == 0 {
			order = append(order, id)
		}
		d.b[id]++
	}
	sizeA, sizeB := float64(len(a)), float64(len(b))
	sum := 0.0
	for _, id := range order {
		sum += math.Abs(float64(d.a[id])/sizeA - float64(d.b[id])/sizeB)
		d.a[id], d.b[id] = 0, 0
	}
	return sum / 2
}

// intern replaces the answers of both sides by integers: one list with a's first, and how many differ.
func intern(a, b []string) (pool []int32, distinct int) {
	ids := map[string]int32{}
	pool = make([]int32, 0, len(a)+len(b))
	for _, side := range [][]string{a, b} {
		for _, answer := range side {
			id, ok := ids[answer]
			if !ok {
				id = int32(len(ids))
				ids[answer] = id
			}
			pool = append(pool, id)
		}
	}
	return pool, len(ids)
}

// TotalVariation is the total variation distance between the distributions of two sets of answers: 0
// (equal) to 1 (disjoint).
func TotalVariation(a, b []string) float64 {
	if len(a) == 0 || len(b) == 0 {
		return 0
	}
	pool, distinct := intern(a, b)
	return newDistances(distinct).between(pool[:len(a)], pool[len(a):])
}

// random is a small seeded generator (mulberry32), so a comparison of two files always gives the same
// p-value.
type random uint32

func (state *random) next() float64 {
	*state += 0x6d2b79f5
	t := uint32(*state)
	t = (t ^ t>>15) * (t | 1)
	t ^= t + (t^t>>7)*(t|61)
	return float64(t^t>>14) / (1 << 32)
}

func shuffle(items []int32, random *random) {
	for i := len(items) - 1; i > 0; i-- {
		j := int(random.next() * float64(i+1))
		items[i], items[j] = items[j], items[i]
	}
}

// PromptDistance is how far apart the two sides' answers to one prompt are.
type PromptDistance struct {
	// Prompt is the index of the prompt in the probe set.
	Prompt   int     `json:"prompt"`
	Distance float64 `json:"distance"`
	SamplesA int     `json:"samplesA"`
	SamplesB int     `json:"samplesB"`
}

// SamplingComparison is how two sides' sampled answers compare over all prompts.
type SamplingComparison struct {
	// Compared is how many prompts both sides sampled at least MinSamples times.
	Compared int `json:"compared"`
	// Informative is how many of those have answers that can show a shift: more than one answer was given,
	// and some answer was given more than once. A prompt always answered alike can only show a swapped
	// model; one never answered the same way twice shows nothing.
	Informative int `json:"informative"`
	// Statistic is the mean total variation distance over the compared prompts (nil: none).
	Statistic *float64 `json:"statistic"`
	// ExpectedIfSame is what that mean is on average when both sides come from one source, at these sample
	// sizes.
	ExpectedIfSame *float64 `json:"expectedIfSame"`
	// PValue is the share of shuffles with a statistic at least as large (nil: none compared).
	PValue *float64 `json:"pValue"`
	// Prompts are the compared prompts, largest distance first.
	Prompts []PromptDistance `json:"prompts"`
}

// CompareSamples compares two sides' answers per prompt (a[i] and b[i] answer prompt i). Prompts either
// side sampled fewer than MinSamples times are left out. permutations 0 means DefaultPermutations.
func CompareSamples(a, b [][]string, permutations int, seed uint32) SamplingComparison {
	if permutations == 0 {
		permutations = DefaultPermutations
	}
	type pair struct {
		pool  []int32
		split int
		*distances
	}
	var pairs []pair
	result := SamplingComparison{Prompts: []PromptDistance{}}
	statistic := 0.0
	for i := range min(len(a), len(b)) {
		if len(a[i]) < MinSamples || len(b[i]) < MinSamples {
			continue
		}
		pool, distinct := intern(a[i], b[i])
		p := pair{pool, len(a[i]), newDistances(distinct)}
		pairs = append(pairs, p)
		distance := p.between(pool[:p.split], pool[p.split:])
		statistic += distance
		result.Prompts = append(result.Prompts, PromptDistance{i, distance, len(a[i]), len(b[i])})
		if distinct > 1 && distinct < len(pool) {
			result.Informative++
		}
	}
	result.Compared = len(pairs)
	if len(pairs) == 0 {
		return result
	}
	statistic /= float64(len(pairs))

	generator := random(seed)
	atLeast := 0
	total := 0.0
	for range permutations {
		sum := 0.0
		for _, p := range pairs {
			shuffle(p.pool, &generator)
			sum += p.between(p.pool[:p.split], p.pool[p.split:])
		}
		shuffled := sum / float64(len(pairs))
		total += shuffled
		// The small tolerance keeps equal statistics equal despite the order of floating-point additions.
		if shuffled >= statistic-1e-12 {
			atLeast++
		}
	}
	result.Statistic = &statistic
	result.ExpectedIfSame = new(total / float64(permutations))
	result.PValue = new(float64(atLeast+1) / float64(permutations+1))
	slices.SortStableFunc(result.Prompts, func(x, y PromptDistance) int {
		switch {
		case x.Distance > y.Distance:
			return -1
		case x.Distance < y.Distance:
			return 1
		}
		return 0
	})
	return result
}
