package verifymaxxing

import (
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/LottoLottoLotto/verifymaxxing/internal/fakemodel"
)

var base = fakemodel.Model{Answers: fakemodel.Colours, Seed: 1}

// with gives the base model with changes.
func with(change func(*fakemodel.Model)) fakemodel.Model {
	model := base
	change(&model)
	return model
}

func openAIAt(server *fakemodel.Server) Endpoint {
	return Endpoint{API: OpenAI, BaseURL: server.URL + "/v1", Model: "fake", APIKey: "sk-secret"}
}

func anthropicAt(server *fakemodel.Server) Endpoint {
	return Endpoint{API: Anthropic, BaseURL: server.URL, Model: "claude", APIKey: "ak-secret"}
}

func take(t *testing.T, endpoint Endpoint, options SnapshotOptions) *Snapshot {
	t.Helper()
	snapshot, err := TakeSnapshot(t.Context(), endpoint, BuiltinProbes, options)
	if err != nil {
		t.Fatal(err)
	}
	return snapshot
}

func snapshotOf(t *testing.T, model fakemodel.Model, options SnapshotOptions) *Snapshot {
	t.Helper()
	return take(t, openAIAt(fakemodel.Serve(t, model)), options)
}

func compare(t *testing.T, a, b *Snapshot) *Report {
	t.Helper()
	report, err := CompareSnapshots(a, b, CompareOptions{})
	if err != nil {
		t.Fatal(err)
	}
	return report
}

func TestLogprobPromptsAreAskedTwice(t *testing.T) {
	server := fakemodel.Serve(t, base)
	snapshot := take(t, openAIAt(server), SnapshotOptions{})
	want := 2 * len(BuiltinProbes.Logprobs)
	if got := len(server.Requests()); got != want || snapshot.Reported.Models.Get("fake") != float64(want) {
		t.Errorf("%d requests, models %s", got, text(snapshot.Reported.Models))
	}
	if snapshot.Sampling != nil || slices.Contains(snapshot.Logprobs.Answers, nil) || slices.Contains(snapshot.Logprobs.Repeats, nil) {
		t.Errorf("got %s", text(snapshot))
	}
}

// Seen on llama.cpp: a prompt answered from the prompt cache scored up to 0.30 against the same prompt
// computed fresh. The first snapshot of a fresh server has fresh first answers, a later one only cached.
func TestPromptCacheIsNotMistakenForOtherWeights(t *testing.T) {
	cached := with(func(m *fakemodel.Model) { m.CachedShift = 0.5 })
	server := fakemodel.Serve(t, cached)
	first, later := take(t, openAIAt(server), SnapshotOptions{}), take(t, openAIAt(server), SnapshotOptions{})
	if report := compare(t, first, later); report.Verdict != Same || *report.Logprobs.Score != 0 {
		t.Errorf("got %s", text(report))
	}
	other := snapshotOf(t, with(func(m *fakemodel.Model) { m.CachedShift, m.Shift = 0.5, 1.5 }), SnapshotOptions{})
	if report := compare(t, first, other); report.Verdict != Different {
		t.Errorf("other weights: %s", text(report))
	}
	// Without the second ask the two would be called different, which is what the repeats are for.
	first.Logprobs.Repeats, later.Logprobs.Repeats = nil, nil
	if report := compare(t, first, later); report.Verdict != Different {
		t.Errorf("without repeats: %s", text(report))
	}
}

func TestEndpointWithoutLogprobsIsSampled(t *testing.T) {
	for _, logprobs := range []fakemodel.Logprobs{fakemodel.Absent, fakemodel.Refused} {
		model := with(func(m *fakemodel.Model) { m.Logprobs = logprobs })
		snapshot := snapshotOf(t, model, SnapshotOptions{Samples: 12})
		if snapshot.Logprobs != nil || len(snapshot.Sampling.Answers) != len(BuiltinProbes.Sampling) {
			t.Fatalf("got %s", text(snapshot))
		}
		for _, answers := range snapshot.Sampling.Answers {
			if len(answers) != 12 {
				t.Errorf("%d answers", len(answers))
			}
		}
		_, err := TakeSnapshot(t.Context(), openAIAt(fakemodel.Serve(t, model)), BuiltinProbes, SnapshotOptions{Method: ByLogprobs})
		if err == nil || !strings.Contains(err.Error(), "no answer with logprobs") {
			t.Errorf("--method logprobs: %v", err)
		}
	}
}

// A wrong key or an endpoint that is down must not be taken for one that has no logprobs.
func TestRealErrorsDoNotFallBackToSampling(t *testing.T) {
	for _, status := range []int{401, 403, 429, 500} {
		requests := 0
		server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
			requests++
			w.Header().Set("Retry-After", "0.001")
			w.WriteHeader(status)
		}))
		_, err := TakeSnapshot(t.Context(), Endpoint{API: OpenAI, BaseURL: server.URL, Model: "m"}, BuiltinProbes, SnapshotOptions{})
		server.Close()
		if err == nil || requests > attempts {
			t.Errorf("%d: %v after %d requests", status, err, requests)
		}
	}
}

func TestLogprobsTellQuantizationsApart(t *testing.T) {
	reference := snapshotOf(t, base, SnapshotOptions{})
	for shift, want := range map[float64]Verdict{0.08: Same, 0.7: Different} {
		report := compare(t, reference, snapshotOf(t, with(func(m *fakemodel.Model) { m.Shift = shift }), SnapshotOptions{}))
		if report.Verdict != want || math.Abs(*report.Logprobs.Score-shift) > 1e-9 {
			t.Errorf("shift %v: %s", shift, text(report))
		}
	}
}

func TestSamplingThroughAnthropic(t *testing.T) {
	sampled := func(seed uint64, answers []fakemodel.Answer) *Snapshot {
		server := fakemodel.Serve(t, fakemodel.Model{Answers: answers, Seed: seed})
		snapshot := take(t, anthropicAt(server), SnapshotOptions{})
		for _, request := range server.Requests() {
			if request.Path != "/v1/messages" || request.Header.Get("X-Api-Key") != "ak-secret" || request.Body["logprobs"] != nil {
				t.Fatalf("request %+v", request)
			}
		}
		return snapshot
	}
	august := sampled(1, fakemodel.Colours)
	if stated := august.Reported.Models.Get("fake-20260101"); stated != float64(len(BuiltinProbes.Sampling)*DefaultSamples) {
		t.Errorf("%v answers", stated)
	}
	if report := compare(t, august, sampled(2, fakemodel.Colours)); report.Verdict != Same || report.Input.Kind != InputUnknown {
		t.Errorf("the same model: %s", text(report))
	}
	if report := compare(t, august, sampled(3, fakemodel.Changed)); report.Verdict != Different || *report.Sampling.PValue > 0.001 {
		t.Errorf("another model: %s", text(report))
	}
}

func TestSnapshotFile(t *testing.T) {
	snapshot := snapshotOf(t, base, SnapshotOptions{
		Method: ByBoth, Samples: 10, Label: "run 1",
		now: func() time.Time { return time.Date(2026, 8, 13, 12, 0, 0, 0, time.FixedZone("", 7200)) },
	})
	data := text(snapshot)
	if strings.Contains(data, "sk-secret") {
		t.Error("the snapshot holds the API key")
	}
	read, err := ParseSnapshot([]byte(data))
	if err != nil {
		t.Fatal(err)
	}
	if read.CreatedAt != "2026-08-13T10:00:00.000Z" || text(read) != data || compare(t, read, snapshot).Verdict != Same {
		t.Errorf("read back as %s", text(read))
	}
	for data, want := range map[string]string{
		`{"tool":"verifymaxxing","format":2}`: "snapshot format 2 is not supported",
		`{"tool":"verifymaxxing","format":1}`: "incomplete",
		`{"some":"json"}`:                     "not a vmx snapshot",
		`[]`:                                  "not a vmx snapshot",
		`{"tool":"verifymaxxing","format":1,"logprobs":7}`: "damaged",
	} {
		if _, err := ParseSnapshot([]byte(data)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", data, err)
		}
	}
}

func TestOnlyComparableSnapshotsAreCompared(t *testing.T) {
	own, err := ParseProbeSet([]byte(text(ProbeSet{"own", BuiltinProbes.Logprobs[:4], BuiltinProbes.Sampling[:2]})))
	if err != nil {
		t.Fatal(err)
	}
	builtin := snapshotOf(t, base, SnapshotOptions{})
	ownSet, err := TakeSnapshot(t.Context(), openAIAt(fakemodel.Serve(t, base)), own, SnapshotOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := CompareSnapshots(builtin, ownSet, CompareOptions{}); err == nil || !strings.Contains(err.Error(), "different prompts") {
		t.Errorf("another probe set: %v", err)
	}
	if _, err := TakeSnapshot(t.Context(), openAIAt(fakemodel.Serve(t, base)), own, SnapshotOptions{Against: builtin}); err == nil || !strings.Contains(err.Error(), "different prompts") {
		t.Errorf("a reference with another probe set: %v", err)
	}

	standard := snapshotOf(t, base, SnapshotOptions{Method: BySampling, Samples: 12})
	cool := snapshotOf(t, base, SnapshotOptions{Method: BySampling, Samples: 12, SamplingTemperature: new(0.5)})
	if report := compare(t, cool, standard); report.Verdict != Inconclusive || !strings.Contains(report.Notes[0], "different sampling settings") {
		t.Errorf("other settings: %s", text(report))
	}
	if report := compare(t, builtin, standard); report.Verdict != Inconclusive || len(report.Notes) != 2 {
		t.Errorf("logprobs against samples: %s", text(report))
	}
}

func TestParseProbeSetSaysWhatIsWrong(t *testing.T) {
	for data, want := range map[string]string{
		`[]`:                       "JSON object",
		`3`:                        "JSON object",
		`{"id":""}`:                `"id"`,
		`{"id":"x","sampling":[]}`: `"logprobs"`,
		`{"id":"x","logprobs":[],"sampling":[[]]}`:                                `"sampling"`,
		`{"id":"x","logprobs":[[{"role":"robot","content":"hi"}]],"sampling":[]}`: `"logprobs"`,
		`{"id":"x","logprobs":[[{"role":"user"}]],"sampling":[]}`:                 `"logprobs"`,
	} {
		if _, err := ParseProbeSet([]byte(data)); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s: %v", data, err)
		}
	}
}

func TestSeveralProvidersArePointedOut(t *testing.T) {
	model := func(seed uint64, upstream ...string) fakemodel.Model {
		return with(func(m *fakemodel.Model) { m.Logprobs, m.Seed, m.Upstream = fakemodel.Absent, seed, upstream })
	}
	endpoint := openAIAt(fakemodel.Serve(t, model(1, "alpha")))
	endpoint.ExtraBody = object(t, `{"provider":{"only":["alpha"],"allow_fallbacks":false}}`)
	pinned := take(t, endpoint, SnapshotOptions{Samples: 12})
	if text(pinned.Endpoint.ExtraBody) != text(endpoint.ExtraBody) || !slices.Equal(pinned.Reported.Providers.Keys(), []string{"alpha"}) {
		t.Errorf("got %s", text(pinned))
	}
	unpinned := snapshotOf(t, model(2, "alpha", "beta"), SnapshotOptions{Samples: 12})
	want := []string{
		"different upstream providers answered: alpha / alpha, beta",
		"B was answered by several upstream providers (alpha, beta): its fingerprint mixes them; pin one",
		"the snapshots were taken with different extra request fields",
	}
	if report := compare(t, pinned, unpinned); !slices.Equal(report.Notes, want) {
		t.Errorf("notes %q", report.Notes)
	}
	if report := compare(t, pinned, pinned); len(report.Notes) != 0 {
		t.Errorf("notes %q", report.Notes)
	}
}

// A reasoning model cut off while thinking returns no text; half of this one's responses are like that.
func TestEmptyResponsesAreCountedApart(t *testing.T) {
	model := with(func(m *fakemodel.Model) {
		m.Logprobs, m.Answers = fakemodel.Absent, []fakemodel.Answer{{Text: "blue", Weight: 1}, {Text: "", Weight: 1}}
	})
	sampling := snapshotOf(t, model, SnapshotOptions{Samples: 20}).Sampling
	answered := slices.Concat(sampling.Answers...)
	if slices.Contains(answered, "") || sampling.Empty < 100 || sampling.Empty > 220 || len(answered)+sampling.Empty != 320 || sampling.Failed != 0 {
		t.Errorf("%d answers, %d empty, %d failed", len(answered), sampling.Empty, sampling.Failed)
	}
}

func TestHiddenSystemPromptIsToldApartFromAChangedModel(t *testing.T) {
	both := SnapshotOptions{Method: ByBoth}
	before := snapshotOf(t, base, both)

	changed := compare(t, before, snapshotOf(t, with(func(m *fakemodel.Model) { m.Seed, m.Answers, m.Shift = 2, fakemodel.Changed, 0.4 }), both))
	if changed.Verdict != Different || changed.Input.Kind != InputSame || changed.Input.Compared != 26 {
		t.Errorf("changed model: %s", text(changed))
	}

	prompted := snapshotOf(t, with(func(m *fakemodel.Model) { m.Seed, m.Answers, m.HiddenPromptTokens = 3, fakemodel.Changed, 30 }), both)
	hidden := compare(t, before, prompted)
	if hidden.Verdict != Different || hidden.Input.Kind != InputPrefix || *hidden.Input.Offset != 30 {
		t.Errorf("hidden system prompt: %s", text(hidden))
	}
	if got := hidden.Text(before, prompted); !strings.Contains(got, "not like for like") || !strings.Contains(got, "B read 30 more prompt tokens than A on every one") {
		t.Error(got)
	}
	if back := compare(t, prompted, before); *back.Input.Offset != -30 || !strings.Contains(back.Text(prompted, before), "B read 30 fewer") {
		t.Errorf("the other way round: %s", text(back))
	}

	tokenizer := compare(t, before, snapshotOf(t, with(func(m *fakemodel.Model) { m.TokensPerWord = 1.5 }), SnapshotOptions{}))
	if tokenizer.Input.Kind != InputVaries {
		t.Errorf("another tokenizer: %s", text(tokenizer))
	}
}

func TestSamplingStopsEarlyOnASwappedModelOnly(t *testing.T) {
	reference := take(t, anthropicAt(fakemodel.Serve(t, with(func(m *fakemodel.Model) { m.Seed = 10 }))), SnapshotOptions{})
	for _, c := range []struct {
		name    string
		answers []fakemodel.Answer
		stopped int
		samples int
		verdict Verdict
	}{
		{"swapped", []fakemodel.Answer{{Text: "lantern", Weight: 9}, {Text: "river", Weight: 1}}, 10, 10, Different},
		{"same", fakemodel.Colours, 0, 40, Same},
	} {
		server := fakemodel.Serve(t, fakemodel.Model{Answers: c.answers, Seed: 12})
		snapshot := take(t, anthropicAt(server), SnapshotOptions{Against: reference})
		if snapshot.Sampling.EarlyStoppedAt != c.stopped || len(server.Requests()) != 16*c.samples || compare(t, reference, snapshot).Verdict != c.verdict {
			t.Errorf("%s: stopped at %d after %d requests", c.name, snapshot.Sampling.EarlyStoppedAt, len(server.Requests()))
		}
	}
}

func TestLogprobsStopEarlyOnceTooManyPromptsDiverged(t *testing.T) {
	reference := snapshotOf(t, base, SnapshotOptions{})
	for i, answer := range reference.Logprobs.Answers { // as another model would have answered
		other := words(0, "Something", " else")
		if i >= 2 {
			answer.Tokens, reference.Logprobs.Repeats[i] = other.Tokens, other
		}
	}
	// Prompts 1 and 2 agree, so three asked first cannot prove that more than 2 of 10 diverge.
	server := fakemodel.Serve(t, base)
	if snapshot := take(t, openAIAt(server), SnapshotOptions{Against: reference}); snapshot.Logprobs.EarlyStoppedAt != 0 || len(server.Requests()) != 20 {
		t.Errorf("stopped at %d after %d requests", snapshot.Logprobs.EarlyStoppedAt, len(server.Requests()))
	}

	for i := range 2 {
		other := words(0, "Something", " else")
		reference.Logprobs.Answers[i], reference.Logprobs.Repeats[i] = other, other
	}
	server = fakemodel.Serve(t, base)
	snapshot := take(t, openAIAt(server), SnapshotOptions{Against: reference})
	if snapshot.Logprobs.EarlyStoppedAt != 3 || len(server.Requests()) != 6 || len(snapshot.Logprobs.Answers) != 10 || snapshot.Logprobs.Answers[3] != nil {
		t.Errorf("stopped at %d after %d requests", snapshot.Logprobs.EarlyStoppedAt, len(server.Requests()))
	}
	if report := compare(t, reference, snapshot); report.Verdict != Different || report.Logprobs.Compared != 3 {
		t.Errorf("got %s", text(report))
	}
}

func TestFailuresAndProgressAreReported(t *testing.T) {
	model := fakemodel.Serve(t, base)
	refuse := 0 // prompts asked; every fourth is refused
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if refuse++; refuse%4 == 0 {
			w.WriteHeader(422)
			return
		}
		model.Config.Handler.ServeHTTP(w, r)
	}))
	defer server.Close()
	var progress []int
	failures := 0
	options := SnapshotOptions{
		Method: BySampling, Samples: 10, Concurrency: 1,
		OnProgress: func(done, total int) { progress = append(progress, done, total) },
		OnFailure:  func(error) { failures++ },
	}
	snapshot := take(t, Endpoint{API: OpenAI, BaseURL: server.URL + "/v1", Model: "m"}, options)
	if snapshot.Sampling.Failed != 40 || failures != 40 || len(slices.Concat(snapshot.Sampling.Answers...)) != 120 {
		t.Errorf("%d failed, %d reported", snapshot.Sampling.Failed, failures)
	}
	if len(progress) != 320 || !slices.Equal(progress[:4], []int{1, 160, 2, 160}) || progress[318] != 160 {
		t.Errorf("progress %v", progress)
	}
	model.Config.Handler = http.NotFoundHandler()
	if _, err := TakeSnapshot(t.Context(), Endpoint{API: OpenAI, BaseURL: server.URL, Model: "m"}, BuiltinProbes, options); err == nil || err.Error() != "every sampling request failed" {
		t.Errorf("got %v", err)
	}
}
