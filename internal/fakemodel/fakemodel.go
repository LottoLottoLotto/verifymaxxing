// Package fakemodel serves a made-up model on both API styles, for tests.
package fakemodel

import (
	"encoding/json"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
)

// Logprobs says how a model answers requests for logprobs.
type Logprobs int

const (
	Reported Logprobs = iota
	Absent            // left out of the answer
	Refused           // the request gets status 400
)

// Answer is a sampled answer and how often it is given, relative to the others.
type Answer struct {
	Text   string
	Weight float64
}

// Model is what an endpoint serves.
type Model struct {
	// Shift is added to every logprob: a little is another machine, a lot another quantization.
	Shift    float64
	Logprobs Logprobs
	Answers  []Answer
	Seed     uint64
	// HiddenPromptTokens are of a system prompt the endpoint adds to every request without saying so.
	HiddenPromptTokens int
	// TokensPerWord differs with the tokenizer, so with the model family; 0 means 1.
	TokensPerWord float64
	// Upstream are the providers an aggregator spreads the requests over, in turn.
	Upstream []string
	// CachedShift is added to the logprobs of a prompt answered before: an engine's prompt cache at work.
	CachedShift float64
}

// Colours are the answers of the usual model, Changed those of one that answers differently.
var (
	Colours = []Answer{{"blue", 5}, {"red", 3}, {"green", 2}}
	Changed = []Answer{{"blue", 2}, {"red", 3}, {"green", 2}, {"teal", 4}}
)

// Request is one request the server got.
type Request struct {
	Path   string
	Header http.Header
	Body   map[string]any
}

// Server is a running endpoint. Its OpenAI-style base URL is URL + "/v1", its Anthropic one URL.
type Server struct {
	*httptest.Server
	model    Model
	mu       sync.Mutex
	random   *rand.Rand
	seen     map[string]bool
	requests []Request
}

// Serve starts an endpoint that is stopped at the end of the test.
func Serve(t testing.TB, model Model) *Server {
	s := &Server{model: model, random: rand.New(rand.NewPCG(model.Seed, 0)), seen: map[string]bool{}}
	s.Server = httptest.NewServer(http.HandlerFunc(s.answer))
	t.Cleanup(s.Close)
	return s
}

// Requests are the requests so far.
func (s *Server) Requests() []Request {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]Request(nil), s.requests...)
}

func (s *Server) sample() string {
	total := 0.0
	for _, a := range s.model.Answers {
		total += a.Weight
	}
	at := s.random.Float64() * total
	for _, a := range s.model.Answers {
		if at -= a.Weight; at < 0 {
			return a.Text
		}
	}
	return s.model.Answers[len(s.model.Answers)-1].Text
}

type object = map[string]any

func (s *Server) answer(w http.ResponseWriter, r *http.Request) {
	var body object
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.requests = append(s.requests, Request{r.URL.Path, r.Header, body})

	words, prompt := 0, ""
	for _, message := range body["messages"].([]any) {
		prompt = message.(object)["content"].(string)
		words += len(strings.Split(prompt, " "))
	}
	perWord := s.model.TokensPerWord
	if perWord == 0 {
		perWord = 1
	}
	usage := object{"prompt_tokens": int(math.Round(float64(words)*perWord)) + s.model.HiddenPromptTokens}

	wantLogprobs := body["logprobs"] == true
	response := object{"model": "fake"}
	switch {
	case r.URL.Path == "/v1/messages":
		response = object{"model": "fake-20260101", "content": []any{object{"type": "text", "text": s.sample()}}}
	case r.URL.Path != "/v1/chat/completions":
		http.NotFound(w, r)
		return
	case wantLogprobs && s.model.Logprobs == Refused:
		w.WriteHeader(http.StatusBadRequest)
		response = object{"error": "logprobs are not supported"}
	case wantLogprobs && s.model.Logprobs == Reported:
		tokens := strings.Split(prompt, " ")
		tokens = tokens[:min(12, len(tokens))]
		shift := s.model.Shift
		if s.seen[prompt] {
			shift += s.model.CachedShift
		}
		s.seen[prompt] = true
		content := []any{}
		for i, token := range tokens {
			logprob := -0.1 - float64(i%3)*0.2 + shift
			content = append(content, object{"token": token, "logprob": logprob, "top_logprobs": []any{
				object{"token": token, "logprob": logprob}, object{"token": token + "~", "logprob": logprob - 1.5},
			}})
		}
		usage["completion_tokens"] = len(tokens)
		response["usage"] = usage
		response["choices"] = []any{object{"message": object{"content": strings.Join(tokens, " ")}, "logprobs": object{"content": content}}}
	default:
		text := "An answer."
		if !wantLogprobs {
			text = s.sample()
		}
		if n := len(s.model.Upstream); n > 0 {
			response["provider"] = s.model.Upstream[len(s.requests)%n]
		}
		response["usage"] = usage
		response["choices"] = []any{object{"message": object{"content": text}}}
	}
	json.NewEncoder(w).Encode(response)
}
