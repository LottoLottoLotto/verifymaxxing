package verifymaxxing

import (
	"bytes"
	"context"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// Asking an endpoint for one completion: OpenAI-style chat completions (OpenAI, OpenRouter, vLLM,
// llama.cpp, and most hosted or local servers) or Anthropic's Messages API.

// API is the request style an endpoint speaks.
type API string

const (
	OpenAI    API = "openai"
	Anthropic API = "anthropic"
)

// Endpoint is where a model is served.
type Endpoint struct {
	API API
	// BaseURL is, OpenAI-style, the URL ending in /v1 (or wherever chat/completions lives); for Anthropic
	// the origin.
	BaseURL string
	Model   string
	// APIKey is sent when not empty, and never stored in a snapshot.
	APIKey string
	// ExtraBody holds fields added to every request body, for what an aggregator needs to serve one model
	// one way: on OpenRouter, {"provider": {"only": ["<provider>"], "allow_fallbacks": false}} pins the
	// provider. The tool's own fields (model, messages, token limit, temperature, logprobs) are not
	// overridden.
	ExtraBody *Object
}

// completionRequest is one question to an endpoint.
type completionRequest struct {
	messages  []Message
	maxTokens int
	// temperature nil: not sent, the endpoint's default applies (some models accept no other).
	temperature *float64
	// topLogprobs is how many alternatives to ask for per token; 0: no logprobs asked.
	topLogprobs int
}

// completion is what a 2xx response says.
type completion struct {
	text string
	// logprobs is nil when none were asked for, or the endpoint returned none usable.
	logprobs *LogprobAnswer
	// model is the name the response states (often more exact than the one asked for); empty: not stated.
	model             string
	systemFingerprint string
	// provider is the upstream provider an aggregator says answered (OpenRouter's "provider").
	provider string
	// promptTokens is the input the endpoint says it read (usage.prompt_tokens, Anthropic
	// usage.input_tokens): the request as the model saw it, with whatever system prompt and template the
	// endpoint added. nil: not stated.
	promptTokens *float64
}

// EndpointError: the endpoint answered with an error status.
type EndpointError struct {
	Status int
	Body   string
}

func (e *EndpointError) Error() string {
	return fmt.Sprintf("endpoint answered %d: %s", e.Status, truncate(e.Body, 300))
}

const (
	attempts       = 4
	requestTimeout = 2 * time.Minute
	maxRetryAfter  = 30 * time.Second
)

// client asks one endpoint.
type client struct {
	endpoint Endpoint
	http     *http.Client
	// sleep waits between tries (replaced by tests).
	sleep func(context.Context, time.Duration) error
	// completionTokens: the endpoint refused max_tokens and wants max_completion_tokens (newer OpenAI
	// models).
	completionTokens atomic.Bool
}

func sleep(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

// buildRequest gives the URL, headers and body of the HTTP request.
func buildRequest(endpoint Endpoint, request completionRequest, maxTokensField string) (string, http.Header, *Object) {
	base := strings.TrimRight(endpoint.BaseURL, "/")
	header := http.Header{"Content-Type": {"application/json"}, "User-Agent": {"vmx/" + Version}}
	body := &Object{}
	for _, key := range endpoint.ExtraBody.Keys() {
		body.Set(key, endpoint.ExtraBody.Get(key))
	}
	body.Set("model", endpoint.Model)

	if endpoint.API == Anthropic {
		header.Set("anthropic-version", "2023-06-01")
		if endpoint.APIKey != "" {
			header.Set("x-api-key", endpoint.APIKey)
		}
		var system []string
		messages := []any{}
		for _, message := range request.messages {
			if message.Role == "system" {
				system = append(system, message.Content)
			} else {
				messages = append(messages, message.object())
			}
		}
		body.Set("max_tokens", float64(request.maxTokens))
		body.Set("messages", messages)
		if text := strings.Join(system, "\n\n"); text != "" {
			body.Set("system", text)
		}
		if request.temperature != nil {
			body.Set("temperature", *request.temperature)
		}
		return base + "/v1/messages", header, body
	}

	if endpoint.APIKey != "" {
		header.Set("Authorization", "Bearer "+endpoint.APIKey)
	}
	messages := make([]any, 0, len(request.messages))
	for _, message := range request.messages {
		messages = append(messages, message.object())
	}
	body.Set("messages", messages)
	body.Set(maxTokensField, float64(request.maxTokens))
	if request.temperature != nil {
		body.Set("temperature", *request.temperature)
	}
	if request.topLogprobs > 0 {
		body.Set("logprobs", true)
		body.Set("top_logprobs", float64(request.topLogprobs))
	}
	return base + "/chat/completions", header, body
}

// textOf joins the text of a message's content: a string, or a list of parts of which some are text.
func textOf(content any) string {
	if text, ok := content.(string); ok {
		return text
	}
	parts, _ := content.([]any)
	var b strings.Builder
	for _, part := range parts {
		part, _ := part.(*Object)
		if part.Get("type") == "text" {
			text, _ := part.Get("text").(string)
			b.WriteString(text)
		}
	}
	return b.String()
}

func parseCompletion(api API, value any) completion {
	body, _ := value.(*Object)
	var result completion
	result.model, _ = body.Get("model").(string)
	usage, _ := body.Get("usage").(*Object)
	count := "prompt_tokens"
	if api == Anthropic {
		count = "input_tokens"
	}
	if tokens, ok := usage.Get(count).(float64); ok {
		result.promptTokens = &tokens
	}
	if api == Anthropic {
		result.text = textOf(body.Get("content"))
		return result
	}
	message, _ := firstChoice(body).Get("message").(*Object)
	result.text = textOf(message.Get("content"))
	result.logprobs = parseLogprobAnswer(body)
	result.systemFingerprint, _ = body.Get("system_fingerprint").(string)
	result.provider, _ = body.Get("provider").(string)
	return result
}

// complete asks for one completion. Rate limits, server errors and network failures are tried again; the
// error is an *EndpointError when the last answer was an error status.
func (c *client) complete(ctx context.Context, request completionRequest) (completion, error) {
	for attempt := 0; ; attempt++ {
		field := "max_tokens"
		if c.completionTokens.Load() {
			field = "max_completion_tokens"
		}
		response, body, err := c.post(ctx, request, field)
		wait := time.Second << attempt
		switch {
		case response == nil: // no answer: network failure
		case err != nil: // cut off while answering
			return completion{}, err
		case response.StatusCode/100 == 2:
			value, err := ParseJSON(bytes.TrimPrefix(body, []byte("\ufeff")))
			if err != nil {
				return completion{}, fmt.Errorf("the endpoint's answer is not JSON: %w", err)
			}
			return parseCompletion(c.endpoint.API, value), nil
		default:
			status := response.StatusCode
			err = &EndpointError{status, strings.ToValidUTF8(string(body), "\ufffd")}
			if status == http.StatusBadRequest && c.endpoint.API == OpenAI && field == "max_tokens" && bytes.Contains(body, []byte("max_completion_tokens")) {
				// Decided by what this request sent: others under way at the same time are refused too.
				c.completionTokens.Store(true)
				attempt--
				continue
			}
			if status != http.StatusTooManyRequests && status < 500 {
				return completion{}, err
			}
			if seconds, parseErr := strconv.ParseFloat(response.Header.Get("Retry-After"), 64); parseErr == nil && seconds > 0 {
				wait = time.Duration(min(seconds, maxRetryAfter.Seconds()) * float64(time.Second))
			}
		}
		if attempt+1 >= attempts {
			return completion{}, err
		}
		if err := c.sleep(ctx, wait); err != nil {
			return completion{}, err
		}
	}
}

// post sends the request and reads the whole answer. The response is nil when there was none.
func (c *client) post(ctx context.Context, request completionRequest, maxTokensField string) (*http.Response, []byte, error) {
	url, header, body := buildRequest(c.endpoint, request, maxTokensField)
	ctx, cancel := context.WithTimeout(ctx, requestTimeout)
	defer cancel()
	httpRequest, err := http.NewRequestWithContext(ctx, http.MethodPost, url, bytes.NewReader(appendJSON(nil, body, false, 0)))
	if err != nil {
		return nil, nil, err
	}
	httpRequest.Header = header
	response, err := c.http.Do(httpRequest)
	if err != nil {
		return nil, nil, err
	}
	defer response.Body.Close()
	data, err := io.ReadAll(response.Body)
	return response, data, err
}
