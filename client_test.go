package verifymaxxing

import (
	"context"
	"errors"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

var briefly = completionRequest{
	messages:  []Message{{Role: "system", Content: "Be brief."}, {Role: "user", Content: "Name one colour."}},
	maxTokens: 24,
}

func object(t *testing.T, data string) *Object {
	t.Helper()
	return parseBody(t, []byte(data))
}

func TestBuildRequest(t *testing.T) {
	openai := Endpoint{API: OpenAI, BaseURL: "https://example.test/v1/", Model: "m", APIKey: "sk-test"}
	anthropic := Endpoint{API: Anthropic, BaseURL: "https://api.anthropic.com", Model: "claude", APIKey: "ak-test"}
	greedy := briefly
	greedy.temperature, greedy.topLogprobs = new(0.0), 5
	pinned := openai
	pinned.ExtraBody = object(t, `{"provider":{"only":["a"]},"model":"another","messages":[],"seed":7}`)

	const messages = `"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"Name one colour."}]`
	for name, c := range map[string]struct {
		endpoint  Endpoint
		request   completionRequest
		field     string
		url, body string
	}{
		"sends only what was asked": {openai, briefly, "max_tokens",
			"https://example.test/v1/chat/completions", `{"model":"m",` + messages + `,"max_tokens":24}`},
		"greedy with logprobs": {openai, greedy, "max_completion_tokens",
			"https://example.test/v1/chat/completions", `{"model":"m",` + messages + `,"max_completion_tokens":24,"temperature":0,"logprobs":true,"top_logprobs":5}`},
		"extra fields do not replace the request": {pinned, briefly, "max_tokens",
			"https://example.test/v1/chat/completions", `{"provider":{"only":["a"]},"model":"m",` + messages + `,"seed":7,"max_tokens":24}`},
		"Anthropic: system prompt apart, no logprobs": {anthropic, greedy, "max_tokens",
			"https://api.anthropic.com/v1/messages", `{"model":"claude","max_tokens":24,"messages":[{"role":"user","content":"Name one colour."}],"system":"Be brief.","temperature":0}`},
	} {
		url, header, body := buildRequest(c.endpoint, c.request, c.field)
		if url != c.url || text(body) != c.body {
			t.Errorf("%s: got %s %s", name, url, text(body))
		}
		if c.endpoint.API == OpenAI && header.Get("Authorization") != "Bearer sk-test" ||
			c.endpoint.API == Anthropic && (header.Get("X-Api-Key") != "ak-test" || header.Get("Anthropic-Version") == "" || header.Get("Authorization") != "") {
			t.Errorf("%s: headers %v", name, header)
		}
	}
	openai.APIKey = ""
	if _, header, _ := buildRequest(openai, briefly, "max_tokens"); header.Get("Authorization") != "" {
		t.Error("an authorization header without a key")
	}
}

func TestParseCompletion(t *testing.T) {
	got := parseCompletion(Anthropic, object(t, `{"model":"claude-x","content":[{"type":"thinking","thinking":"hm"},{"type":"text","text":"Bl"},{"type":"text","text":"ue"}],"usage":{"input_tokens":14}}`))
	if got.text != "Blue" || got.model != "claude-x" || *got.promptTokens != 14 || got.logprobs != nil {
		t.Errorf("Anthropic: %+v", got)
	}
	got = parseCompletion(OpenAI, object(t, `{"model":"gpt-x","system_fingerprint":"fp_1","provider":"P","usage":{"prompt_tokens":25,"completion_tokens":1},
		"choices":[{"message":{"content":"Blue"},"logprobs":{"content":[{"token":"Blue","logprob":-0.1,"top_logprobs":[]}]}}]}`))
	if got.text != "Blue" || got.model != "gpt-x" || got.systemFingerprint != "fp_1" || got.provider != "P" || *got.promptTokens != 25 || got.logprobs.Tokens[0].Token != "Blue" {
		t.Errorf("OpenAI: %+v", got)
	}
	// A reasoning model out of tokens, and answers that are no completion at all.
	for _, body := range []string{`{"choices":[{"message":{"content":null}}]}`, `{"choices":[]}`, `[]`, `"x"`, `null`} {
		value, _ := ParseJSON([]byte(body))
		if got := parseCompletion(OpenAI, value); got != (completion{}) {
			t.Errorf("%s: %+v", body, got)
		}
	}
}

type reply struct {
	status     int
	body       string
	retryAfter string
}

// scripted answers with replies in turn, the last one from then on, and records requests and waits.
func scripted(t *testing.T, replies ...reply) (c *client, bodies *[]string, waits *[]time.Duration) {
	bodies, waits = &[]string{}, &[]time.Duration{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		next := replies[min(len(*bodies), len(replies)-1)]
		*bodies = append(*bodies, string(data))
		if next.retryAfter != "" {
			w.Header().Set("Retry-After", next.retryAfter)
		}
		w.WriteHeader(next.status)
		io.WriteString(w, next.body)
	}))
	t.Cleanup(server.Close)
	return &client{
		endpoint: Endpoint{API: OpenAI, BaseURL: server.URL, Model: "m"},
		http:     server.Client(),
		sleep: func(_ context.Context, d time.Duration) error {
			*waits = append(*waits, d)
			return nil
		},
	}, bodies, waits
}

var blue = reply{status: 200, body: `{"choices":[{"message":{"content":"Blue"}}]}`}

func TestRetries(t *testing.T) {
	for name, c := range map[string]struct {
		replies []reply
		status  int // of the error; 0: success
		waits   []time.Duration
	}{
		"rate limit and server error": {[]reply{{429, "slow down", ""}, {503, "busy", ""}, blue}, 0, []time.Duration{time.Second, 2 * time.Second}},
		"stated wait":                 {[]reply{{429, "", "7"}, {429, "", "600"}, blue}, 0, []time.Duration{7 * time.Second, 30 * time.Second}},
		"stated wait that is a date":  {[]reply{{429, "", "Wed, 21 Oct 2026 07:28:00 GMT"}, blue}, 0, []time.Duration{time.Second}},
		"refused":                     {[]reply{{400, "logprobs are not supported", ""}, blue}, 400, nil},
		"down for good":               {[]reply{{500, "down", ""}}, 500, []time.Duration{time.Second, 2 * time.Second, 4 * time.Second}},
	} {
		client, bodies, waits := scripted(t, c.replies...)
		got, err := client.complete(t.Context(), briefly)
		var refused *EndpointError
		if c.status == 0 && (err != nil || got.text != "Blue") || c.status != 0 && (!errors.As(err, &refused) || refused.Status != c.status) {
			t.Errorf("%s: %+v, %v", name, got, err)
		}
		if !slices.Equal(*waits, c.waits) || len(*bodies) != len(c.waits)+1 {
			t.Errorf("%s: %d requests, waits %v", name, len(*bodies), *waits)
		}
	}
}

func TestNetworkFailureIsRetried(t *testing.T) {
	client, _, waits := scripted(t, blue)
	client.endpoint.BaseURL = "http://127.0.0.1:1"
	if _, err := client.complete(t.Context(), briefly); err == nil || len(*waits) != attempts-1 {
		t.Errorf("%v after waits %v", err, *waits)
	}
}

func TestAnswerThatIsNotJSON(t *testing.T) {
	client, bodies, _ := scripted(t, reply{200, "<html>", ""})
	if _, err := client.complete(t.Context(), briefly); err == nil || !strings.Contains(err.Error(), "not JSON") || len(*bodies) != 1 {
		t.Errorf("%v after %d requests", err, len(*bodies))
	}
}

// All requests under way when the endpoint first refuses max_tokens must be asked again, not only the
// first one refused.
func TestMaxCompletionTokensWithRequestsAtOnce(t *testing.T) {
	const together = 4
	var arrived sync.WaitGroup
	arrived.Add(together)
	var mu sync.Mutex
	old, renamed := 0, 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, _ := io.ReadAll(r.Body)
		if strings.Contains(string(data), `"max_completion_tokens":24`) && !strings.Contains(string(data), `"max_tokens"`) {
			mu.Lock()
			renamed++
			mu.Unlock()
			io.WriteString(w, blue.body)
			return
		}
		mu.Lock()
		old++
		mu.Unlock()
		arrived.Done()
		arrived.Wait() // answer none before all have been sent
		w.WriteHeader(400)
		io.WriteString(w, `{"error":{"message":"Unsupported parameter: 'max_tokens'. Use 'max_completion_tokens' instead."}}`)
	}))
	defer server.Close()
	c := &client{endpoint: Endpoint{API: OpenAI, BaseURL: server.URL, Model: "m"}, http: server.Client(), sleep: sleep}
	for i, outcome := range runPool(together, together, func(int) (completion, error) { return c.complete(t.Context(), briefly) }, func() {}) {
		if outcome.err != nil {
			t.Errorf("request %d: %v", i, outcome.err)
		}
	}
	if _, err := c.complete(t.Context(), briefly); err != nil {
		t.Error(err)
	}
	if old != together || renamed != together+1 {
		t.Errorf("%d requests with max_tokens, %d with max_completion_tokens", old, renamed)
	}
}
