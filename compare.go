package verifymaxxing

import (
	"bytes"
	"fmt"
	"math"
	"slices"
	"strings"
)

// Comparing two snapshots: by logprobs where both have them, by sampled answers where both have them.

// Verdict is the outcome of a comparison.
type Verdict string

const (
	// Different: the two snapshots do not come from the same model served the same way.
	Different Verdict = "different"
	// Same: no difference was found. With logprobs that is strong evidence of the same weights; with
	// sampling it only means none showed at this number of samples.
	Same Verdict = "same"
	// Inconclusive: too little in common to say.
	Inconclusive Verdict = "inconclusive"
)

// CompareOptions tune CompareSnapshots; nil means the default.
type CompareOptions struct {
	Thresholds *Thresholds
	// Alpha: a sampling p-value at or below this is a difference.
	Alpha *float64
}

// InputKind says whether both sides read the same input.
type InputKind string

const (
	// InputSame: equal on every compared prompt.
	InputSame InputKind = "same"
	// InputPrefix: one side read the same number of extra tokens on every prompt: an added system prompt or
	// another template.
	InputPrefix InputKind = "prefix"
	// InputVaries: the counts differ by varying amounts: another tokenizer, so another model family.
	InputVaries InputKind = "varies"
	// InputUnknown: no prompt for which both sides stated a count.
	InputUnknown InputKind = "unknown"
)

// InputComparison says whether both sides read the same input, from the prompt tokens each endpoint said
// it read for the same request. A difference means a system prompt, chat template or tokenizer differs, so
// a difference in the answers cannot be put down to the weights.
type InputComparison struct {
	Kind      InputKind `json:"kind"`
	Compared  int       `json:"compared"`
	Differing int       `json:"differing"`
	// Offset is B minus A where it is the same on every prompt.
	Offset *float64 `json:"offset"`
}

// LogprobReport is the logprob part of a report.
type LogprobReport struct {
	LogprobComparison
	Thresholds Thresholds `json:"thresholds"`
	Verdict    Verdict    `json:"verdict"`
}

// SamplingReport is the sampling part of a report.
type SamplingReport struct {
	SamplingComparison
	Alpha   float64 `json:"alpha"`
	Verdict Verdict `json:"verdict"`
}

// Report is the comparison of two snapshots.
type Report struct {
	Verdict  Verdict         `json:"verdict"`
	Input    InputComparison `json:"input"`
	Logprobs *LogprobReport  `json:"logprobs"`
	Sampling *SamplingReport `json:"sampling"`
	// Notes are things worth knowing that are not the verdict: methods left out and why, changed model
	// names.
	Notes []string `json:"notes"`
}

// CompareInput compares the prompt tokens two snapshots state for the same prompts.
func CompareInput(a, b *Snapshot) InputComparison {
	var deltas []float64
	add := func(tokensA, tokensB []*float64) {
		for i := range min(len(tokensA), len(tokensB)) {
			if tokensA[i] != nil && tokensB[i] != nil {
				deltas = append(deltas, *tokensB[i]-*tokensA[i])
			}
		}
	}
	if a.Logprobs != nil && b.Logprobs != nil {
		add(a.Logprobs.PromptTokens, b.Logprobs.PromptTokens)
	}
	if a.Sampling != nil && b.Sampling != nil {
		add(a.Sampling.PromptTokens, b.Sampling.PromptTokens)
	}
	if len(deltas) == 0 {
		return InputComparison{Kind: InputUnknown}
	}
	result := InputComparison{Kind: InputVaries, Compared: len(deltas)}
	constant := true
	for _, delta := range deltas {
		if delta != 0 {
			result.Differing++
		}
		constant = constant && delta == deltas[0]
	}
	if constant {
		result.Kind, result.Offset = InputPrefix, &deltas[0]
		if result.Differing == 0 {
			result.Kind = InputSame
		}
	}
	return result
}

func sortedKeys(counts *Object) []string {
	keys := counts.Keys()
	slices.Sort(keys)
	return keys
}

func names(counts *Object) string {
	if counts.Len() == 0 {
		return "none stated"
	}
	return strings.Join(sortedKeys(counts), ", ")
}

func sameObject(a, b *Object) bool {
	return bytes.Equal(appendJSON(nil, a, false, 0), appendJSON(nil, b, false, 0))
}

// CompareSnapshots compares two snapshots taken with the same probe set; it fails when they were not.
func CompareSnapshots(a, b *Snapshot, options CompareOptions) (*Report, error) {
	if a.ProbeSet.Hash != b.ProbeSet.Hash {
		return nil, fmt.Errorf("the snapshots answered different prompts (%s %s and %s %s) and cannot be compared", a.ProbeSet.ID, a.ProbeSet.Hash, b.ProbeSet.ID, b.ProbeSet.Hash)
	}
	thresholds, alpha := DefaultThresholds, DefaultAlpha
	if options.Thresholds != nil {
		thresholds = *options.Thresholds
	}
	if options.Alpha != nil {
		alpha = *options.Alpha
	}
	report := &Report{Verdict: Inconclusive, Input: CompareInput(a, b), Notes: []string{}}
	note := func(format string, args ...any) { report.Notes = append(report.Notes, fmt.Sprintf(format, args...)) }

	switch {
	case a.Logprobs != nil && b.Logprobs != nil && a.Logprobs.Params != b.Logprobs.Params:
		note("logprobs not compared: the snapshots were taken with different logprob settings")
	case a.Logprobs != nil && b.Logprobs != nil:
		comparison := CompareLogprobAsks(a.Logprobs.asks(), b.Logprobs.asks(), thresholds)
		report.Logprobs = &LogprobReport{comparison, thresholds, Inconclusive}
		switch {
		case comparison.Agree == nil:
			note("logprobs inconclusive: %d prompts answered by both, %d needed", comparison.Compared, MinComparedPrompts)
		case *comparison.Agree:
			report.Logprobs.Verdict = Same
		default:
			report.Logprobs.Verdict = Different
		}
	case a.Logprobs != nil || b.Logprobs != nil:
		note("logprobs not compared: only one snapshot has them")
	}

	switch {
	case a.Sampling != nil && b.Sampling != nil && !a.Sampling.Params.equal(b.Sampling.Params):
		note("sampled answers not compared: the snapshots were taken with different sampling settings")
	case a.Sampling != nil && b.Sampling != nil:
		comparison := CompareSamples(a.Sampling.Answers, b.Sampling.Answers, 0, 1)
		report.Sampling = &SamplingReport{comparison, alpha, Inconclusive}
		switch {
		case comparison.PValue == nil:
			note("sampled answers inconclusive: no prompt has %d samples on both sides", MinSamples)
		case *comparison.PValue <= alpha:
			report.Sampling.Verdict = Different
		default:
			report.Sampling.Verdict = Same
		}
	case a.Sampling != nil || b.Sampling != nil:
		note("sampled answers not compared: only one snapshot has them")
	}

	for _, stated := range []struct {
		format string
		a, b   *Object
	}{
		{"the responses state different model names: %s / %s", a.Reported.Models, b.Reported.Models},
		{"the responses state different system fingerprints: %s / %s", a.Reported.SystemFingerprints, b.Reported.SystemFingerprints},
		{"different upstream providers answered: %s / %s", a.Reported.Providers, b.Reported.Providers},
	} {
		if !slices.Equal(sortedKeys(stated.a), sortedKeys(stated.b)) {
			note(stated.format, names(stated.a), names(stated.b))
		}
	}
	for _, side := range []struct {
		name      string
		providers *Object
	}{{"A", a.Reported.Providers}, {"B", b.Reported.Providers}} {
		if side.providers.Len() > 1 {
			note("%s was answered by several upstream providers (%s): its fingerprint mixes them; pin one", side.name, names(side.providers))
		}
	}
	if !sameObject(a.Endpoint.ExtraBody, b.Endpoint.ExtraBody) {
		note("the snapshots were taken with different extra request fields")
	}

	// A difference by either method decides; otherwise either method's "same" does.
	for _, verdict := range []Verdict{Same, Different} {
		if report.Logprobs != nil && report.Logprobs.Verdict == verdict || report.Sampling != nil && report.Sampling.Verdict == verdict {
			report.Verdict = verdict
		}
	}
	return report, nil
}

func describe(s *Snapshot) string {
	label := ""
	if s.Label != nil && *s.Label != "" {
		label = *s.Label + ": "
	}
	return fmt.Sprintf("%s%s at %s, %s UTC", label, s.Endpoint.Model, s.Endpoint.BaseURL, strings.Replace(truncate(s.CreatedAt, 16), "T", " ", 1))
}

func fixedOr(value *float64, digits int) string {
	if value == nil {
		return "n/a"
	}
	return fixed(*value, digits)
}

func percent(share float64) string {
	return numberText(math.Round(share*100)) + "%"
}

func (r *Report) headline() string {
	switch r.Verdict {
	case Different:
		switch r.Input.Kind {
		case InputSame:
			return "DIFFERENT: both sides read the same input and answer differently, so the model or how it is run differs."
		case InputPrefix:
			return "DIFFERENT, but not like for like: one side read extra input, which may be all that changed."
		case InputVaries:
			return "DIFFERENT: the two sides do not even tokenise the request alike. They are not the same model family."
		}
		return "DIFFERENT: A and B do not answer alike. Whether they read the same input is not known."
	case Same:
		if r.Logprobs != nil && r.Logprobs.Verdict == Same {
			return "SAME: the logprobs agree within the thresholds for identical weights."
		}
		return "NO DIFFERENCE DETECTED at this number of samples (not proof that they are the same)."
	}
	return "INCONCLUSIVE: the snapshots have too little in common to say."
}

func (c InputComparison) describe() string {
	switch c.Kind {
	case InputSame:
		return fmt.Sprintf("the same prompt tokens on all %d prompts: neither side adds a system prompt or uses another template", c.Compared)
	case InputPrefix:
		direction := "more"
		if *c.Offset < 0 {
			direction = "fewer"
		}
		return fmt.Sprintf("B read %s %s prompt tokens than A on every one of %d prompts: one side adds a system prompt or uses another chat template, so a difference in the answers cannot be put down to the model", numberText(math.Abs(*c.Offset)), direction, c.Compared)
	case InputVaries:
		return fmt.Sprintf("the prompt token counts differ on %d of %d prompts, by varying amounts: the two sides use different tokenizers or templates", c.Differing, c.Compared)
	}
	return "the endpoints did not both state prompt token counts, so a changed system prompt cannot be ruled out"
}

// Text is the report for a terminal; a and b are the snapshots it compares.
func (r *Report) Text(a, b *Snapshot) string {
	lines := []string{"A  " + describe(a), "B  " + describe(b), "", r.headline(), "", "Input: " + r.Input.describe() + ".", ""}
	add := func(format string, args ...any) { lines = append(lines, fmt.Sprintf(format, args...)) }
	if l := r.Logprobs; l != nil {
		diverged := "n/a"
		if l.DivergedFraction != nil {
			diverged = percent(*l.DivergedFraction)
		}
		add("Logprobs (%s): %d prompts compared", l.Verdict, l.Compared)
		add("  mean |Δlogprob| %s  (same weights: at most %s)", fixedOr(l.Score, 3), numberText(l.Thresholds.MaxScore))
		add("  diverged prompts %s  (same weights: at most %s)", diverged, percent(l.Thresholds.MaxDiverged))
	}
	if s := r.Sampling; s != nil {
		verdict := string(s.Verdict)
		if s.Verdict == Same {
			verdict = "no difference detected"
		}
		pValue := fixedOr(s.PValue, 4)
		if s.PValue != nil && *s.PValue < 0.0001 {
			pValue = exponential(*s.PValue, 1)
		}
		add("Sampled answers (%s): %d prompts compared, %d of them able to show a shift", verdict, s.Compared, s.Informative)
		add("  mean distance %s  (expected from one source at these sample sizes: %s)", fixedOr(s.Statistic, 3), fixedOr(s.ExpectedIfSame, 3))
		add("  p-value %s  (different at or below %s)", pValue, numberText(s.Alpha))
		var top []string
		for _, p := range s.Prompts[:min(3, len(s.Prompts))] {
			top = append(top, fmt.Sprintf("#%d %s", p.Prompt+1, fixed(p.Distance, 2)))
		}
		if len(top) > 0 {
			add("  largest per-prompt distances: %s", strings.Join(top, ", "))
		}
	}
	if len(r.Notes) > 0 {
		lines = append(lines, "")
		for _, note := range r.Notes {
			lines = append(lines, "Note: "+note)
		}
	}
	return strings.Join(lines, "\n")
}
