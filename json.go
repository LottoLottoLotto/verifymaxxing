package verifymaxxing

import (
	"bytes"
	"encoding/json"
	"math"
	"math/big"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"
)

// Snapshots and probe hashes are defined by what JavaScript's JSON.stringify writes: vmx up to 0.2.0 was
// a Node program. This file reads JSON keeping the order of object fields and writes it the same way, so
// a probe set has the same hash and a snapshot the same bytes as before.

// Object is a JSON object that keeps the order of its fields. A nil *Object is empty.
type Object struct {
	keys   []string
	values map[string]any
}

// Get returns the value of a field: nil, bool, float64, string, []any or *Object.
func (o *Object) Get(key string) any {
	if o == nil {
		return nil
	}
	return o.values[key]
}

// Set adds a field, or replaces the value of one that is there and keeps its place.
func (o *Object) Set(key string, value any) {
	if _, ok := o.values[key]; !ok {
		if o.values == nil {
			o.values = map[string]any{}
		}
		o.keys = append(o.keys, key)
	}
	o.values[key] = value
}

// Len is the number of fields.
func (o *Object) Len() int {
	if o == nil {
		return 0
	}
	return len(o.keys)
}

// Keys lists the fields in JavaScript's order: array indices ascending, then the rest as they were added.
func (o *Object) Keys() []string {
	if o == nil {
		return nil
	}
	var indices []uint64
	for _, key := range o.keys {
		if n, ok := arrayIndex(key); ok {
			indices = append(indices, n)
		}
	}
	if len(indices) == 0 {
		return slices.Clone(o.keys)
	}
	slices.Sort(indices)
	keys := make([]string, 0, len(o.keys))
	for _, n := range indices {
		keys = append(keys, strconv.FormatUint(n, 10))
	}
	for _, key := range o.keys {
		if _, ok := arrayIndex(key); !ok {
			keys = append(keys, key)
		}
	}
	return keys
}

func arrayIndex(key string) (uint64, bool) {
	if key == "" || key[0] < '0' || key[0] > '9' || (len(key) > 1 && key[0] == '0') {
		return 0, false
	}
	n, err := strconv.ParseUint(key, 10, 32)
	return n, err == nil && n < math.MaxUint32
}

// MarshalJSON writes the fields in the order of Keys.
func (o *Object) MarshalJSON() ([]byte, error) {
	return appendJSON(nil, o, false, 0), nil
}

// UnmarshalJSON reads a JSON object.
func (o *Object) UnmarshalJSON(data []byte) error {
	value, err := ParseJSON(data)
	if err != nil {
		return err
	}
	if parsed, ok := value.(*Object); ok {
		*o = *parsed
		return nil
	}
	return json.Unmarshal(data, &map[string]any{}) // the standard error for a value that is no object
}

// ParseJSON reads one JSON value as nil, bool, float64, string, []any or *Object.
func ParseJSON(data []byte) (any, error) {
	var valid json.RawMessage
	if err := json.Unmarshal(data, &valid); err != nil {
		return nil, err
	}
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.UseNumber()
	return readValue(decoder)
}

func readValue(decoder *json.Decoder) (any, error) {
	token, err := decoder.Token()
	if err != nil {
		return nil, err
	}
	switch token := token.(type) {
	case json.Number:
		n, _ := strconv.ParseFloat(string(token), 64) // out of range gives ±Inf, as in JavaScript
		return n, nil
	case json.Delim:
		if token == '[' {
			list := []any{}
			for decoder.More() {
				value, err := readValue(decoder)
				if err != nil {
					return nil, err
				}
				list = append(list, value)
			}
			_, err := decoder.Token()
			return list, err
		}
		object := &Object{}
		for decoder.More() {
			key, err := decoder.Token()
			if err != nil {
				return nil, err
			}
			value, err := readValue(decoder)
			if err != nil {
				return nil, err
			}
			object.Set(key.(string), value)
		}
		_, err := decoder.Token()
		return object, err
	default:
		return token, nil
	}
}

// Stringify writes any value as JSON.stringify does; with indent, one space per level.
func Stringify(value any, indent bool) ([]byte, error) {
	var buffer bytes.Buffer
	encoder := json.NewEncoder(&buffer)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(value); err != nil {
		return nil, err
	}
	parsed, err := ParseJSON(buffer.Bytes())
	if err != nil {
		return nil, err
	}
	return appendJSON(make([]byte, 0, buffer.Len()), parsed, indent, 0), nil
}

func appendJSON(dst []byte, value any, indent bool, depth int) []byte {
	newline := func(dst []byte, depth int) []byte {
		if !indent {
			return dst
		}
		dst = append(dst, '\n')
		for range depth {
			dst = append(dst, ' ')
		}
		return dst
	}
	switch value := value.(type) {
	case bool:
		return strconv.AppendBool(dst, value)
	case float64:
		if math.IsInf(value, 0) || math.IsNaN(value) {
			return append(dst, "null"...)
		}
		return appendNumber(dst, value)
	case string:
		return appendString(dst, value)
	case []any:
		if len(value) == 0 {
			return append(dst, "[]"...)
		}
		dst = append(dst, '[')
		for i, item := range value {
			if i > 0 {
				dst = append(dst, ',')
			}
			dst = appendJSON(newline(dst, depth+1), item, indent, depth+1)
		}
		return append(newline(dst, depth), ']')
	case *Object:
		if value.Len() == 0 {
			return append(dst, "{}"...)
		}
		dst = append(dst, '{')
		for i, key := range value.Keys() {
			if i > 0 {
				dst = append(dst, ',')
			}
			dst = append(appendString(newline(dst, depth+1), key), ':')
			if indent {
				dst = append(dst, ' ')
			}
			dst = appendJSON(dst, value.values[key], indent, depth+1)
		}
		return append(newline(dst, depth), '}')
	default:
		return append(dst, "null"...)
	}
}

func appendString(dst []byte, s string) []byte {
	const hex = "0123456789abcdef"
	dst = append(dst, '"')
	for i := 0; i < len(s); {
		c := s[i]
		if c >= utf8.RuneSelf {
			r, size := utf8.DecodeRuneInString(s[i:])
			dst = utf8.AppendRune(dst, r)
			i += size
			continue
		}
		i++
		switch {
		case c == '"' || c == '\\':
			dst = append(dst, '\\', c)
		case c == '\b':
			dst = append(dst, '\\', 'b')
		case c == '\t':
			dst = append(dst, '\\', 't')
		case c == '\n':
			dst = append(dst, '\\', 'n')
		case c == '\f':
			dst = append(dst, '\\', 'f')
		case c == '\r':
			dst = append(dst, '\\', 'r')
		case c < ' ':
			dst = append(dst, '\\', 'u', '0', '0', hex[c>>4], hex[c&15])
		default:
			dst = append(dst, c)
		}
	}
	return append(dst, '"')
}

// appendNumber writes a finite number as JavaScript's String(n) does.
func appendNumber(dst []byte, n float64) []byte {
	if n == 0 {
		return append(dst, '0') // also for -0
	}
	if abs := math.Abs(n); abs >= 1e-6 && abs < 1e21 {
		return strconv.AppendFloat(dst, n, 'f', -1, 64)
	}
	return append(dst, exponential(n, -1)...)
}

// exponential formats n in exponent notation without zeros in front of the exponent (1e-7, not 1e-07).
func exponential(n float64, digits int) string {
	mantissa, exponent, _ := strings.Cut(strconv.FormatFloat(n, 'e', digits, 64), "e")
	return mantissa + "e" + exponent[:1] + strings.TrimLeft(exponent[1:], "0")
}

func numberText(n float64) string {
	return string(appendNumber(nil, n))
}

// fixed formats a finite number as JavaScript's toFixed does: the exact value rounded, halves away from
// zero (0.125 is 0.13, where Go's %.2f gives 0.12).
func fixed(n float64, digits int) string {
	return new(big.Rat).SetFloat64(n).FloatString(digits)
}

// isSpace reports what JavaScript's trim and \s count as white space.
func isSpace(r rune) bool {
	switch r {
	case '\t', '\n', '\v', '\f', '\r', ' ', 0xa0, 0x1680, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000, 0xfeff:
		return true
	}
	return r >= 0x2000 && r <= 0x200a
}

// truncate cuts s to at most limit UTF-16 code units, the measure of a JavaScript string. A character
// cut in half becomes U+FFFD, which is also how such a half reads back from an older snapshot.
func truncate(s string, limit int) string {
	units := 0
	for i, r := range s {
		size := 1
		if r > 0xffff {
			size = 2
		}
		if units+size > limit {
			if units < limit {
				return s[:i] + string(utf8.RuneError)
			}
			return s[:i]
		}
		units += size
	}
	return s
}
