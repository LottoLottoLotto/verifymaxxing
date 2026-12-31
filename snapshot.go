// Package verifymaxxing fingerprints what a model endpoint serves and compares fingerprints: TakeSnapshot
// asks an endpoint a fixed set of prompts, CompareSnapshots says whether two sets of answers come from the
// same model served the same way.
package verifymaxxing

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"sync"
	"time"
)

// Version is the version of vmx, kept in every snapshot.
const Version = "0.3.0"

const (
	// DefaultSamples is how many samples are taken per sampling prompt.
	DefaultSamples = 40
	// DefaultConcurrency is how many requests run at once.
	DefaultConcurrency = 4
	// DefaultAlpha is the p-value at or below which sampled answers count as different.
	DefaultAlpha = 0.001
	// DefaultSamplingMaxTokens limits a sampled answer. The answers are a word or two; the room is for
	// reasoning models, which think first (some 50 to 100 tokens on these prompts) and answer nothing when
	// cut off before the answer.
	DefaultSamplingMaxTokens = 512

	logprobMaxTokens = 64
	format           = 1
	tool             = "verifymaxxing"
)

// LogprobParams are the settings logprob answers were taken with.
type LogprobParams struct {
	MaxTokens      int `json:"maxTokens"`
	TopLogprobs    int `json:"topLogprobs"`
	ComparedTokens int `json:"comparedTokens"`
}

// SamplingParams are the settings sampled answers were taken with.
type SamplingParams struct {
	MaxTokens int `json:"maxTokens"`
	// Temperature nil: the endpoint's default.
	Temperature *float64 `json:"temperature"`
}

func (p SamplingParams) equal(q SamplingParams) bool {
	if p.Temperature == nil || q.Temperature == nil {
		return p == q
	}
	return p.MaxTokens == q.MaxTokens && *p.Temperature == *q.Temperature
}

// Snapshot is what one endpoint answered to a probe set at one moment, kept as a JSON file so it can be
// compared with another endpoint's, or with the same endpoint's months later.
type Snapshot struct {
	Format    int     `json:"format"`
	Tool      string  `json:"tool"`
	Version   string  `json:"version"`
	CreatedAt string  `json:"createdAt"`
	Label     *string `json:"label"`
	// Endpoint is where it was taken and with which extra request fields; the API key is never stored.
	Endpoint SnapshotEndpoint `json:"endpoint"`
	ProbeSet ProbeSetRef      `json:"probeSet"`
	Reported Reported         `json:"reported"`
	// Logprobs and Sampling are nil when not taken.
	Logprobs *LogprobAnswers `json:"logprobs"`
	Sampling *SampledAnswers `json:"sampling"`
}

// SnapshotEndpoint is the endpoint as a snapshot records it.
type SnapshotEndpoint struct {
	API       API     `json:"api"`
	BaseURL   string  `json:"baseUrl"`
	Model     string  `json:"model"`
	ExtraBody *Object `json:"extraBody,omitempty"`
}

// ProbeSetRef names the probe set a snapshot answered.
type ProbeSetRef struct {
	ID   string `json:"id"`
	Hash string `json:"hash"`
}

// Reported counts how often each model name, system fingerprint and upstream provider (as an aggregator
// names it) was stated in the responses.
type Reported struct {
	Models             *Object `json:"models"`
	SystemFingerprints *Object `json:"systemFingerprints"`
	Providers          *Object `json:"providers,omitempty"`
}

// LogprobAnswers are greedy answers with logprobs, one per logprob prompt (nil: no usable answer).
type LogprobAnswers struct {
	Params  LogprobParams    `json:"params"`
	Answers []*LogprobAnswer `json:"answers"`
	// Repeats are the answers to the same prompts asked again at once, which an endpoint with a prompt
	// cache computes from its cache (see CompareLogprobAsks).
	Repeats []*LogprobAnswer `json:"repeats,omitempty"`
	// PromptTokens are the input tokens the endpoint said it read for each prompt (nil: not stated).
	PromptTokens []*float64 `json:"promptTokens"`
	// EarlyStoppedAt is how many prompts were asked when a difference from the reference was proven.
	EarlyStoppedAt int `json:"earlyStoppedAt,omitempty"`
}

func (l *LogprobAnswers) asks() []PromptAsks {
	asks := make([]PromptAsks, len(l.Answers))
	for i, answer := range l.Answers {
		asks[i] = PromptAsks{answer}
		if i < len(l.Repeats) {
			asks[i] = append(asks[i], l.Repeats[i])
		}
	}
	return asks
}

// SampledAnswers are normalised sampled answers per sampling prompt.
type SampledAnswers struct {
	Params  SamplingParams `json:"params"`
	Answers [][]string     `json:"answers"`
	// Failed counts requests that got no response. Empty counts responses without answer text (a reasoning
	// model that ran out of tokens while thinking); neither is counted as an answer.
	Failed       int        `json:"failed"`
	Empty        int        `json:"empty"`
	PromptTokens []*float64 `json:"promptTokens"`
	// EarlyStoppedAt is the samples per prompt taken when a difference from the reference was proven.
	EarlyStoppedAt int `json:"earlyStoppedAt,omitempty"`
}

// Method says how an endpoint is fingerprinted.
type Method string

const (
	// Auto takes logprobs when the endpoint reports them, and samples otherwise.
	Auto       Method = "auto"
	ByLogprobs Method = "logprobs"
	BySampling Method = "sample"
	ByBoth     Method = "both"
)

// SnapshotOptions tune TakeSnapshot; zero values mean the defaults.
type SnapshotOptions struct {
	Method            Method
	Samples           int
	Concurrency       int
	SamplingMaxTokens int
	// SamplingTemperature nil: none is sent and the endpoint's default applies.
	SamplingTemperature *float64
	Label               string
	// Against is a reference snapshot for sequential early stopping:
	//   - logprobs stop once more prompts diverged than Thresholds.MaxDiverged allows of all of them;
	//   - sampling evaluates alpha-spending checkpoints (10, 20, 40 samples), so a swapped model stops
	//     early while the overall false-alarm rate stays at or below Alpha.
	Against    *Snapshot
	Alpha      *float64
	Thresholds *Thresholds
	// OnProgress is called after each finished request, one call at a time.
	OnProgress func(done, total int)
	// OnFailure is called for each request that got no response once its retries were spent.
	OnFailure func(error)
	// HTTP replaces the default HTTP client.
	HTTP *http.Client

	now   func() time.Time
	sleep func(context.Context, time.Duration) error
}

type outcome[T any] struct {
	value T
	err   error
}

// runPool runs task for 0 to n-1 with at most limit at once; outcomes in that order.
func runPool[T any](n, limit int, task func(int) (T, error), onDone func()) []outcome[T] {
	outcomes := make([]outcome[T], n)
	next := make(chan int)
	var workers sync.WaitGroup
	var reporting sync.Mutex
	for range min(limit, n) {
		workers.Go(func() {
			for i := range next {
				outcomes[i].value, outcomes[i].err = task(i)
				reporting.Lock()
				onDone()
				reporting.Unlock()
			}
		})
	}
	for i := range n {
		next <- i
	}
	close(next)
	workers.Wait()
	return outcomes
}

func count(into *Object, value string) {
	if value != "" {
		n, _ := into.Get(value).(float64)
		into.Set(value, n+1)
	}
}

// taker takes one snapshot.
type taker struct {
	SnapshotOptions
	client     *client
	probes     ProbeSet
	alpha      float64
	thresholds Thresholds
	progress   func()

	mu       sync.Mutex // guards reported
	reported Reported
}

func (t *taker) ask(ctx context.Context, request completionRequest) (completion, error) {
	answer, err := t.client.complete(ctx, request)
	if err != nil {
		return answer, err
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	count(t.reported.Models, answer.model)
	count(t.reported.SystemFingerprints, answer.systemFingerprint)
	count(t.reported.Providers, answer.provider)
	return answer, nil
}

func (t *taker) failed(err error) {
	if t.OnFailure != nil {
		t.OnFailure(err)
	}
}

func logprobRequest(messages []Message) completionRequest {
	return completionRequest{messages, logprobMaxTokens, new(0.0), TopLogprobs}
}

// TakeSnapshot fingerprints an endpoint with probes. It fails when the endpoint gives nothing usable.
func TakeSnapshot(ctx context.Context, endpoint Endpoint, probes ProbeSet, options SnapshotOptions) (*Snapshot, error) {
	hash := probes.Hash()
	if against := options.Against; against != nil && against.ProbeSet.Hash != hash {
		return nil, fmt.Errorf("the reference snapshot answered different prompts (%s %s vs %s %s)", against.ProbeSet.ID, against.ProbeSet.Hash, probes.ID, hash)
	}
	t := &taker{
		SnapshotOptions: options,
		probes:          probes,
		alpha:           DefaultAlpha,
		thresholds:      DefaultThresholds,
		reported:        Reported{&Object{}, &Object{}, &Object{}},
	}
	if t.Method == "" {
		t.Method = Auto
	}
	if t.Samples == 0 {
		t.Samples = DefaultSamples
	}
	if t.Concurrency == 0 {
		t.Concurrency = DefaultConcurrency
	}
	if t.SamplingMaxTokens == 0 {
		t.SamplingMaxTokens = DefaultSamplingMaxTokens
	}
	if t.Alpha != nil {
		t.alpha = *t.Alpha
	}
	if t.Thresholds != nil {
		t.thresholds = *t.Thresholds
	}
	if t.now == nil {
		t.now = time.Now
	}
	t.client = &client{endpoint: endpoint, http: t.HTTP, sleep: t.sleep}
	if t.client.http == nil {
		transport := http.DefaultTransport.(*http.Transport).Clone()
		transport.MaxIdleConnsPerHost = t.Concurrency // otherwise all but two connections are remade per request
		defer transport.CloseIdleConnections()
		t.client.http = &http.Client{Transport: transport}
	}
	if t.client.sleep == nil {
		t.client.sleep = sleep
	}

	// Whether the endpoint reports logprobs, from the first logprob prompt (its answer is kept).
	var first *completion
	wantLogprobs := t.Method == ByLogprobs || t.Method == ByBoth
	if t.Method == Auto && endpoint.API == OpenAI && len(probes.Logprobs) > 0 {
		answer, err := t.ask(ctx, logprobRequest(probes.Logprobs[0]))
		var refused *EndpointError
		switch {
		case err == nil:
			first = &answer
			wantLogprobs = answer.logprobs != nil
		case errors.As(err, &refused) && refused.Status < 500 && refused.Status != http.StatusUnauthorized &&
			refused.Status != http.StatusForbidden && refused.Status != http.StatusTooManyRequests:
			// A request the endpoint refuses (logprobs or temperature 0 unsupported) means sampling;
			// anything else is real.
		default:
			return nil, err
		}
	}
	wantSampling := t.Method == BySampling || t.Method == ByBoth || t.Method == Auto && !wantLogprobs

	done, total := 0, 0
	if wantLogprobs {
		total += len(probes.Logprobs)
	}
	if wantSampling {
		total += len(probes.Sampling) * t.Samples
	}
	t.progress = func() {
		done++
		if t.OnProgress != nil {
			t.OnProgress(done, total)
		}
	}

	snapshot := &Snapshot{
		Format:   format,
		Tool:     tool,
		Version:  Version,
		Endpoint: SnapshotEndpoint{endpoint.API, endpoint.BaseURL, endpoint.Model, endpoint.ExtraBody},
		ProbeSet: ProbeSetRef{probes.ID, hash},
	}
	if options.Label != "" {
		snapshot.Label = &options.Label
	}
	var err error
	if wantLogprobs {
		if snapshot.Logprobs, err = t.takeLogprobs(ctx, first); err != nil {
			return nil, err
		}
	}
	if wantSampling {
		if snapshot.Sampling, err = t.takeSamples(ctx); err != nil {
			return nil, err
		}
	}
	snapshot.CreatedAt = t.now().UTC().Format("2006-01-02T15:04:05.000Z")
	snapshot.Reported = t.reported
	return snapshot, nil
}

// takeLogprobs asks every logprob prompt twice. first is the answer to the first one when it was already
// asked.
func (t *taker) takeLogprobs(ctx context.Context, first *completion) (*LogprobAnswers, error) {
	n := len(t.probes.Logprobs)
	result := &LogprobAnswers{
		Params:       LogprobParams{logprobMaxTokens, TopLogprobs, ComparedTokens},
		Answers:      make([]*LogprobAnswer, n),
		Repeats:      make([]*LogprobAnswer, n),
		PromptTokens: make([]*float64, n),
	}
	var firstErr error
	// askRange asks prompts from to to-1.
	askRange := func(from, to int) {
		outcomes := runPool(to-from, t.Concurrency, func(i int) (completion, error) {
			i += from
			request := logprobRequest(t.probes.Logprobs[i])
			var answer completion
			if i == 0 && first != nil {
				answer = *first
			} else {
				var err error
				if answer, err = t.ask(ctx, request); err != nil {
					return answer, err
				}
			}
			if repeat, err := t.ask(ctx, request); err == nil { // otherwise the first answer stands alone
				result.Repeats[i] = repeat.logprobs
			}
			return answer, nil
		}, t.progress)
		for i, outcome := range outcomes {
			if outcome.err != nil {
				t.failed(outcome.err)
				if firstErr == nil {
					firstErr = outcome.err
				}
				continue
			}
			result.Answers[from+i] = outcome.value.logprobs
			result.PromptTokens[from+i] = outcome.value.promptTokens
		}
	}

	allowed := int(math.Floor(float64(n) * t.thresholds.MaxDiverged))
	if t.Against != nil && t.Against.Logprobs != nil && t.Against.Logprobs.Params == result.Params && n > allowed+1 {
		// The fewest prompts that can prove a difference come first; when all diverge, the rest are not asked.
		head := min(n, max(MinComparedPrompts, allowed+1))
		askRange(0, head)
		interim := CompareLogprobAsks(t.Against.Logprobs.asks(), result.asks()[:head], t.thresholds)
		if interim.Compared >= MinComparedPrompts && interim.diverged > allowed {
			result.EarlyStoppedAt = head
		} else {
			askRange(head, n)
		}
	} else {
		askRange(0, n)
	}

	for _, answer := range result.Answers {
		if answer != nil {
			return result, nil
		}
	}
	if firstErr != nil {
		return nil, fmt.Errorf("the endpoint gave no answer with logprobs (%w); use --method sample", firstErr)
	}
	return nil, errors.New("the endpoint gave no answer with logprobs; use --method sample")
}

// takeSamples samples every sampling prompt, in stages when there is a reference to stop early against.
func (t *taker) takeSamples(ctx context.Context) (*SampledAnswers, error) {
	prompts := t.probes.Sampling
	result := &SampledAnswers{
		Params:       SamplingParams{t.SamplingMaxTokens, t.SamplingTemperature},
		Answers:      make([][]string, len(prompts)),
		PromptTokens: make([]*float64, len(prompts)),
	}
	for i := range result.Answers {
		result.Answers[i] = []string{}
	}
	stages := []int{t.Samples}
	sequential := t.Against != nil && t.Against.Sampling != nil && t.Against.Sampling.Params.equal(result.Params)
	if sequential {
		stages = SequentialStages(t.Samples)
	}
	alphas := AlphaSpendingSchedule(t.alpha, stages)

	taken := 0
	for stage, target := range stages {
		perPrompt := target - taken
		taken = target
		outcomes := runPool(len(prompts)*perPrompt, t.Concurrency, func(i int) (completion, error) {
			return t.ask(ctx, completionRequest{prompts[i/perPrompt], t.SamplingMaxTokens, t.SamplingTemperature, 0})
		}, t.progress)
		for i, outcome := range outcomes {
			prompt := i / perPrompt
			if outcome.err != nil {
				result.Failed++
				t.failed(outcome.err)
				continue
			}
			if result.PromptTokens[prompt] == nil {
				result.PromptTokens[prompt] = outcome.value.promptTokens
			}
			if answer := NormalizeAnswer(outcome.value.text); answer == "" {
				result.Empty++
			} else {
				result.Answers[prompt] = append(result.Answers[prompt], answer)
			}
		}
		if sequential && stage+1 < len(stages) {
			interim := CompareSamples(t.Against.Sampling.Answers, result.Answers, 0, 1)
			if interim.PValue != nil && *interim.PValue <= alphas[stage] {
				result.EarlyStoppedAt = target
				break
			}
		}
	}
	if result.Failed > 0 && result.Failed == len(prompts)*taken {
		return nil, errors.New("every sampling request failed")
	}
	return result, nil
}

// ParseSnapshot reads a snapshot from a file's JSON; it fails when that is not one this version reads.
func ParseSnapshot(data []byte) (*Snapshot, error) {
	value, err := ParseJSON(data)
	if err != nil {
		return nil, err
	}
	object, _ := value.(*Object)
	if object.Get("tool") != tool {
		return nil, errors.New("not a vmx snapshot")
	}
	if object.Get("format") != float64(format) {
		stated, err := Stringify(object.Get("format"), false)
		if err != nil {
			return nil, err
		}
		return nil, fmt.Errorf("snapshot format %s is not supported by this version (reads format %d)", stated, format)
	}
	var snapshot Snapshot
	if err := json.Unmarshal(data, &snapshot); err != nil {
		return nil, fmt.Errorf("snapshot is damaged: %w", err)
	}
	if snapshot.ProbeSet.Hash == "" || snapshot.Endpoint.Model == "" || snapshot.Logprobs == nil && snapshot.Sampling == nil {
		return nil, errors.New("snapshot is incomplete")
	}
	return &snapshot, nil
}
