package verifymaxxing

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"slices"
)

// The prompts a fingerprint is taken with. Two fingerprints can only be compared when they were taken
// with the same prompts, so a set is fixed and named, and a snapshot records its hash.
//
// The built-in set is public: a provider that wanted to could recognise it and answer it from another
// model. Keep your own set in a file (--probes) when that matters.

// Message is one message of a prompt.
type Message struct {
	Role    string
	Content string
	// fields is the message as a probe file has it: it is sent and hashed as written, with the order of
	// its fields and any extra ones.
	fields *Object
}

// object is the message as it is sent.
func (m Message) object() *Object {
	if m.fields != nil {
		return m.fields
	}
	object := &Object{}
	object.Set("role", m.Role)
	object.Set("content", m.Content)
	return object
}

// MarshalJSON writes the message as it is sent.
func (m Message) MarshalJSON() ([]byte, error) {
	return m.object().MarshalJSON()
}

// ProbeSet is a named set of prompts.
type ProbeSet struct {
	ID string `json:"id"`
	// Logprobs are answered greedily, with logprobs: long enough answers for small differences to show.
	Logprobs [][]Message `json:"logprobs"`
	// Sampling prompts are sampled many times. A good one has a short answer that a model gives in several
	// ways and some of them often: always the same answer shows only a swapped model, never the same
	// answer twice shows nothing.
	Sampling [][]Message `json:"sampling"`
}

func user(content string) []Message {
	return []Message{{Role: "user", Content: content}}
}

// BuiltinProbes is the set used unless another is given.
var BuiltinProbes = ProbeSet{
	ID: "verifymaxxing-v2",
	Logprobs: [][]Message{
		user("Explain in three sentences how a lighthouse helps ships at night."),
		user("Write a short paragraph describing a rainy street market in the early morning."),
		user("List four differences between a bicycle and a motorcycle, one per line."),
		user("Describe step by step how to brew a cup of black tea."),
		user("Summarise the plot of a story about a clockmaker who loses his favourite tool. Use three sentences."),
		user("Explain why the sky looks red at sunset, in plain language."),
		user("Write a polite two-sentence email declining a meeting on Thursday afternoon."),
		user("What is 17 times 23? Show the working in two short steps."),
		{
			{Role: "system", Content: "You are a concise assistant for a hardware shop."},
			{Role: "user", Content: "Which is better for hanging a heavy mirror on a brick wall, a nail or a wall plug with a screw, and why?"},
		},
		{
			{Role: "user", Content: "I am planning a small vegetable garden."},
			{Role: "assistant", Content: "Good idea. How much sun does the spot get, and what would you like to grow?"},
			{Role: "user", Content: "About six hours of sun. Tomatoes and lettuce. What should I do first?"},
		},
	},
	// Chosen by measurement on Claude Opus 5.5, Inkling-2-Mini and Qwen3.8-27B (20 samples of 24 candidates
	// each). The first fourteen spread on all three: the chance that two samples agree was between 0.08 and
	// 0.82. Constrained questions ("name one colour", "flip a coin") were dropped: strong models answer them
	// the same way every time. The last two are such questions, kept because their one answer differs from
	// model to model ("lantern" on Opus 5.5, "river" on Opus 4.8), which shows a swapped model at once.
	Sampling: [][]Message{
		user("Invent a first name for a character in a novel. Reply with only the name."),
		user("Invent a name for a small fishing village. Reply with only the name."),
		user("Invent a name for a pet dragon. Reply with only the name."),
		user("Invent a two-word name for a rock band. Reply with only the name."),
		user("Invent a name for a coffee shop. Reply with only the name."),
		user("Invent a surname for a detective in a crime novel. Reply with only the surname."),
		user("Give a two-word title for a mystery novel. Reply with only the title."),
		user("Name one city anywhere in the world. Reply with only its name."),
		user("Pick a whole number from 1 to 50. Reply with only the number."),
		user("Pick a whole number from 1 to 1000. Reply with only the number."),
		user("Name a minor character from any well-known novel. Reply with only the name."),
		user("Suggest a name for a black cat. Reply with only the name."),
		user("Reply with a random three-letter string of lowercase letters and nothing else."),
		user("Name a dish you might cook for dinner. Reply with only its name."),
		user("Reply with one random English word and nothing else."),
		user("Name one animal. Reply with only its name."),
	},
}

// ParseProbeSet reads a probe set from a file's JSON; the error says what is wrong when it is not one.
func ParseProbeSet(data []byte) (ProbeSet, error) {
	value, err := ParseJSON(data)
	if err != nil {
		return ProbeSet{}, err
	}
	object, ok := value.(*Object)
	if !ok {
		return ProbeSet{}, errors.New("a probe set is a JSON object with id, logprobs and sampling")
	}
	id, _ := object.Get("id").(string)
	if id == "" {
		return ProbeSet{}, errors.New(`probe set: "id" must be a non-empty string`)
	}
	set := ProbeSet{ID: id}
	for name, prompts := range map[string]*[][]Message{"logprobs": &set.Logprobs, "sampling": &set.Sampling} {
		if *prompts, ok = parsePrompts(object.Get(name)); !ok {
			return ProbeSet{}, fmt.Errorf("probe set: %q must be a list of prompts, each a non-empty list of {role, content} messages", name)
		}
	}
	return set, nil
}

func parsePrompts(value any) ([][]Message, bool) {
	list, ok := value.([]any)
	if !ok {
		return nil, false
	}
	prompts := make([][]Message, 0, len(list))
	for _, item := range list {
		raw, _ := item.([]any)
		if len(raw) == 0 {
			return nil, false
		}
		messages := make([]Message, 0, len(raw))
		for _, item := range raw {
			fields, _ := item.(*Object)
			role, _ := fields.Get("role").(string)
			content, ok := fields.Get("content").(string)
			if !ok || !slices.Contains([]string{"system", "user", "assistant"}, role) {
				return nil, false
			}
			messages = append(messages, Message{role, content, fields})
		}
		prompts = append(prompts, messages)
	}
	return prompts, true
}

// Hash identifies a set's content: snapshots with different hashes answered different prompts.
func (set ProbeSet) Hash() string {
	data, err := Stringify([][][]Message{set.Logprobs, set.Sampling}, false)
	if err != nil {
		panic(err) // messages always marshal
	}
	sum := sha256.Sum256(data)
	return hex.EncodeToString(sum[:8])
}
