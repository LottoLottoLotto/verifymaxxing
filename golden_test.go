package verifymaxxing

import (
	"encoding/json"
	"os"
	"reflect"
	"slices"
	"testing"
)

// testdata/golden.json was written by vmx 0.2.0, the last version in TypeScript: inputs and what it made
// of them. Snapshots taken then must keep comparing to the same verdicts, scores and p-values, so every
// value here has to be reproduced exactly, to the last bit.
type golden struct {
	Normalize []struct{ Text, Want string }
	Samples   []struct {
		A, B         [][]string
		Permutations int
		Seed         uint32
		Want         SamplingComparison
		TV           float64
	}
	Schedules []struct {
		N      int
		Alpha  float64
		Stages []int
		Alphas []float64
	}
	Answers []struct {
		Body json.RawMessage
		Want *LogprobAnswer
	}
	Asks []struct {
		A, B []PromptAsks
		Want LogprobComparison
	}
	Probes []struct{ Text, Want string }
	JSON   []struct{ Text, Flat, Indented string }
	Fixed  []struct {
		N      float64
		Digits int
		Want   string
	}
	Reports []struct {
		A, B       json.RawMessage
		Alpha      float64
		Thresholds Thresholds
		JSON       string
		Text       string
		Error      string
	}
}

func readGolden(t *testing.T) golden {
	t.Helper()
	data, err := os.ReadFile("testdata/golden.json")
	if err != nil {
		t.Fatal(err)
	}
	var g golden
	if err := json.Unmarshal(data, &g); err != nil {
		t.Fatal(err)
	}
	return g
}

func parseBody(t *testing.T, data []byte) *Object {
	t.Helper()
	value, err := ParseJSON(data)
	if err != nil {
		t.Fatal(err)
	}
	object, _ := value.(*Object)
	return object
}

func TestGolden(t *testing.T) {
	g := readGolden(t)
	t.Run("normalize", func(t *testing.T) {
		for _, c := range g.Normalize {
			if got := NormalizeAnswer(c.Text); got != c.Want {
				t.Errorf("NormalizeAnswer(%q) = %q, want %q", c.Text, got, c.Want)
			}
		}
	})
	t.Run("samples", func(t *testing.T) {
		for i, c := range g.Samples {
			if got := CompareSamples(c.A, c.B, c.Permutations, c.Seed); !reflect.DeepEqual(got, c.Want) {
				t.Errorf("case %d: got %s, want %s", i, text(got), text(c.Want))
			}
			if got := TotalVariation(c.A[0], c.B[0]); got != c.TV {
				t.Errorf("case %d: total variation %v, want %v", i, got, c.TV)
			}
		}
	})
	t.Run("schedules", func(t *testing.T) {
		for _, c := range g.Schedules {
			stages := SequentialStages(c.N)
			if alphas := AlphaSpendingSchedule(c.Alpha, stages); !slices.Equal(stages, c.Stages) || !slices.Equal(alphas, c.Alphas) {
				t.Errorf("%d samples at %v: got %v %v, want %v %v", c.N, c.Alpha, stages, alphas, c.Stages, c.Alphas)
			}
		}
	})
	t.Run("answers", func(t *testing.T) {
		for i, c := range g.Answers {
			if got := parseLogprobAnswer(parseBody(t, c.Body)); !reflect.DeepEqual(got, c.Want) {
				t.Errorf("case %d: %s\n got %s\nwant %s", i, c.Body, text(got), text(c.Want))
			}
		}
	})
	t.Run("asks", func(t *testing.T) {
		for i, c := range g.Asks {
			if got := CompareLogprobAsks(c.A, c.B, DefaultThresholds); text(got) != text(c.Want) {
				t.Errorf("case %d: got %s, want %s", i, text(got), text(c.Want))
			}
		}
	})
	t.Run("probes", func(t *testing.T) {
		for _, c := range g.Probes {
			set, err := ParseProbeSet([]byte(c.Text))
			if err != nil {
				t.Fatal(err)
			}
			if got := set.Hash(); got != c.Want {
				t.Errorf("hash of %s = %s, want %s", set.ID, got, c.Want)
			}
		}
		if got := BuiltinProbes.Hash(); got != g.Probes[0].Want {
			t.Errorf("the built-in set changed: hash %s, want %s", got, g.Probes[0].Want)
		}
	})
	t.Run("json", func(t *testing.T) {
		for _, c := range g.JSON {
			value, err := ParseJSON([]byte(c.Text))
			if err != nil {
				t.Fatal(err)
			}
			if got := string(appendJSON(nil, value, false, 0)); got != c.Flat {
				t.Errorf("got %s, want %s", got, c.Flat)
			}
			if got := string(appendJSON(nil, value, true, 0)); got != c.Indented {
				t.Errorf("got %s, want %s", got, c.Indented)
			}
		}
	})
	t.Run("fixed", func(t *testing.T) {
		for _, c := range g.Fixed {
			if got := fixed(c.N, c.Digits); got != c.Want {
				t.Errorf("fixed(%v, %d) = %s, want %s", c.N, c.Digits, got, c.Want)
			}
		}
	})
	t.Run("reports", func(t *testing.T) {
		for i, c := range g.Reports {
			a, err := ParseSnapshot(c.A)
			if err != nil {
				t.Fatal(err)
			}
			b, err := ParseSnapshot(c.B)
			if err != nil {
				t.Fatal(err)
			}
			if again, original := text(a), text(c.A); again != original {
				t.Errorf("case %d: the snapshot does not survive reading and writing:\n got %s\nwant %s", i, again, original)
			}
			report, err := CompareSnapshots(a, b, CompareOptions{Thresholds: &c.Thresholds, Alpha: &c.Alpha})
			if err != nil {
				if err.Error() != c.Error {
					t.Errorf("case %d: error %q, want %q", i, err, c.Error)
				}
				continue
			}
			if data, _ := Stringify(report, true); string(data) != c.JSON {
				t.Errorf("case %d: got %s, want %s", i, data, c.JSON)
			}
			if got := report.Text(a, b); got != c.Text {
				t.Errorf("case %d: got\n%s\nwant\n%s", i, got, c.Text)
			}
		}
	})
}

func text(value any) string {
	data, err := Stringify(value, false)
	if err != nil {
		panic(err)
	}
	return string(data)
}
