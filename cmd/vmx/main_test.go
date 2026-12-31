package main

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	vmx "github.com/LottoLottoLotto/verifymaxxing"
	"github.com/LottoLottoLotto/verifymaxxing/internal/fakemodel"
)

// These tests run the built program against a made-up endpoint.

var program string

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "vmx-test-")
	if err != nil {
		panic(err)
	}
	program = filepath.Join(dir, "vmx.exe")
	if out, err := exec.Command("go", "build", "-o", program, ".").CombinedOutput(); err != nil {
		fmt.Printf("go build: %v\n%s", err, out)
		os.Exit(1)
	}
	status := m.Run()
	os.RemoveAll(dir)
	os.Exit(status)
}

type result struct {
	status         int
	stdout, stderr string
}

// vmxIn runs vmx in a directory, with a key for both APIs in the environment.
func vmxIn(t *testing.T, dir string, args ...string) result {
	t.Helper()
	var stdout, stderr strings.Builder
	command := exec.Command(program, args...)
	command.Dir, command.Stdout, command.Stderr = dir, &stdout, &stderr
	command.Env = append(os.Environ(), "OPENAI_API_KEY=sk-openai", "ANTHROPIC_API_KEY=ak-anthropic", "OTHER_KEY=sk-other", "UNSET_KEY=")
	err := command.Run()
	var exit *exec.ExitError
	if err != nil && !errors.As(err, &exit) {
		t.Fatal(err)
	}
	return result{command.ProcessState.ExitCode(), stdout.String(), stderr.String()}
}

func readFile(t *testing.T, path string) *vmx.Snapshot {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	snapshot, err := vmx.ParseSnapshot(data)
	if err != nil {
		t.Fatal(err)
	}
	return snapshot
}

var colours = fakemodel.Model{Answers: fakemodel.Colours, Seed: 1}

func TestSnapshotAndCompare(t *testing.T) {
	dir := t.TempDir()
	snap := func(out string, model fakemodel.Model, args ...string) {
		t.Helper()
		server := fakemodel.Serve(t, model)
		got := vmxIn(t, dir, append([]string{"snapshot", "--base-url", server.URL + "/v1", "--model", "fake", "-o", out}, args...)...)
		if got.status != 0 || !strings.HasPrefix(got.stdout, out+": ") || !strings.Contains(got.stdout, "Model stated by the endpoint: fake\n") {
			t.Fatalf("%s: %+v", out, got)
		}
	}
	quantized, swapped := colours, colours
	quantized.Shift = 0.7
	swapped.Answers, swapped.Seed = fakemodel.Changed, 2
	snap("a.json", colours)
	snap("again.json", colours)
	snap("quant.json", quantized)
	snap("sampled.json", colours, "--method=sample")
	snap("swapped.json", swapped, "--method", "sample")
	snap("warm.json", colours, "--method", "sample", "--temperature", "0.5", "--samples", "10")

	for _, c := range []struct {
		args   []string
		status int
		want   string
	}{
		{[]string{"a.json", "again.json"}, 0, "SAME: the logprobs agree"},
		{[]string{"a.json", "quant.json"}, 1, "DIFFERENT: both sides read the same input"},
		{[]string{"a.json", "quant.json", "--max-score", "0.8"}, 0, "at most 0.8)"},
		{[]string{"sampled.json", "swapped.json"}, 1, "Sampled answers (different)"},
		{[]string{"--alpha", "0", "sampled.json", "swapped.json"}, 0, "NO DIFFERENCE DETECTED"},
		{[]string{"sampled.json", "warm.json"}, 2, "INCONCLUSIVE"},
		{[]string{"a.json", "sampled.json"}, 2, "only one snapshot has them"},
	} {
		got := vmxIn(t, dir, append([]string{"compare"}, c.args...)...)
		if got.status != c.status || !strings.Contains(got.stdout, c.want) || got.stderr != "" {
			t.Errorf("compare %v: %+v", c.args, got)
		}
	}

	got := vmxIn(t, dir, "compare", "a.json", "quant.json", "--json")
	var report struct {
		Verdict  string
		Input    struct{ Kind string }
		Logprobs struct{ Score float64 }
	}
	if err := json.Unmarshal([]byte(got.stdout), &report); err != nil || got.status != 1 || report.Verdict != "different" || report.Input.Kind != "same" || report.Logprobs.Score < 0.69 {
		t.Errorf("compare --json: %v %+v", err, got)
	}
}

func TestSnapshotOptionsReachTheEndpoint(t *testing.T) {
	dir := t.TempDir()
	model := colours
	model.Logprobs = fakemodel.Absent
	model.Upstream = []string{"alpha", "beta"}
	server := fakemodel.Serve(t, model)
	probes := `{"id":"own","logprobs":[],"sampling":[[{"role":"user","content":"Name one colour."}]]}`
	if err := os.WriteFile(filepath.Join(dir, "probes.json"), []byte(probes), 0o644); err != nil {
		t.Fatal(err)
	}
	got := vmxIn(t, dir, "snapshot", "--base-url", server.URL+"/v1", "--model", "vendor/fake 1", "--key-env", "OTHER_KEY",
		"--extra-body", `{"seed":7}`, "--samples", "12", "--temperature", "0.5", "--sampling-max-tokens", "99", "--concurrency", "3",
		"--probes", "probes.json", "--label=-x-")
	if got.status != 0 || !strings.Contains(got.stdout, "12 sampled answers\n") || !strings.Contains(got.stdout, "Upstream provider: alpha, beta\n") && !strings.Contains(got.stdout, "Upstream provider: beta, alpha\n") ||
		!strings.Contains(got.stderr, "12/12 requests") || !strings.Contains(got.stderr, "several upstream providers") {
		t.Fatalf("got %+v", got)
	}
	requests := server.Requests()
	if len(requests) != 12 {
		t.Errorf("%d requests", len(requests))
	}
	for _, request := range requests {
		if body := request.Body; request.Header.Get("Authorization") != "Bearer sk-other" || body["seed"] != 7.0 || body["temperature"] != 0.5 || body["max_tokens"] != 99.0 || body["model"] != "vendor/fake 1" {
			t.Errorf("request %+v", request)
		}
	}
	files, _ := filepath.Glob(filepath.Join(dir, "snapshots", "*"))
	if len(files) != 1 || !regexp.MustCompile(`^vendor_fake_1-\d{8}-\d{4}\.json$`).MatchString(filepath.Base(files[0])) {
		t.Fatalf("default file names: %v", files)
	}
	snapshot := readFile(t, files[0])
	if *snapshot.Label != "-x-" || snapshot.ProbeSet.ID != "own" || snapshot.Endpoint.ExtraBody.Get("seed") != 7.0 || snapshot.Version != vmx.Version {
		t.Errorf("got %+v", snapshot)
	}
}

func TestSnapshotThroughAnthropic(t *testing.T) {
	dir := t.TempDir()
	server := fakemodel.Serve(t, colours)
	got := vmxIn(t, dir, "snapshot", "--api", "anthropic", "--base-url", server.URL, "--model", "claude", "--samples", "10", "-oc.json")
	if got.status != 0 || !strings.Contains(got.stdout, "c.json: 160 sampled answers") {
		t.Fatalf("got %+v", got)
	}
	if request := server.Requests()[0]; request.Path != "/v1/messages" || request.Header.Get("X-Api-Key") != "ak-anthropic" {
		t.Errorf("request %+v", request)
	}
}

func TestSnapshotAgainst(t *testing.T) {
	dir := t.TempDir()
	swapped := colours
	swapped.Answers = []fakemodel.Answer{{Text: "lantern", Weight: 1}}
	reference, other := fakemodel.Serve(t, colours), fakemodel.Serve(t, swapped)
	for _, c := range []struct{ url, out, want string }{
		{reference.URL, "ref.json", "640 sampled answers\n"},
		{other.URL, "check.json", "160 sampled answers (early-stopped at 10 samples/prompt)\n"},
	} {
		args := []string{"snapshot", "--method", "sample", "--base-url", c.url + "/v1", "--model", "fake", "--out", c.out, "--key-env", "UNSET_KEY"}
		if c.out == "check.json" {
			args = append(args, "--against", "ref.json", "--alpha", "0.002")
		}
		got := vmxIn(t, dir, args...)
		if got.status != 0 || !strings.Contains(got.stdout, c.want) || !strings.Contains(got.stderr, "No API key in $UNSET_KEY") {
			t.Fatalf("%s: %+v", c.out, got)
		}
	}
	if n := len(other.Requests()); n != 160 {
		t.Errorf("%d requests", n)
	}
	if got := vmxIn(t, dir, "compare", "ref.json", "check.json"); got.status != 1 {
		t.Errorf("got %+v", got)
	}
}

func TestSnapshotFailuresAreSummarised(t *testing.T) {
	server := fakemodel.Serve(t, colours)
	got := vmxIn(t, t.TempDir(), "snapshot", "--method", "sample", "--samples", "1", "--base-url", server.URL+"/nowhere", "--model", "fake")
	if got.status != 3 || !strings.Contains(got.stderr, "vmx: every sampling request failed") {
		t.Errorf("got %+v", got)
	}
	silent := colours
	silent.Answers = []fakemodel.Answer{{Text: "", Weight: 1}}
	server = fakemodel.Serve(t, silent)
	got = vmxIn(t, t.TempDir(), "snapshot", "--method", "sample", "--samples", "1", "--base-url", server.URL+"/v1", "--model", "fake")
	if got.status != 0 || !strings.Contains(got.stderr, "Warning: 16 of 16 responses had no answer text") {
		t.Errorf("got %+v", got)
	}
}

func TestProbesCanBeEditedAndUsed(t *testing.T) {
	dir := t.TempDir()
	if got := vmxIn(t, dir, "probes"); got.status != 0 || !strings.HasPrefix(got.stdout, "verifymaxxing-v2 (hash b7f56110e8fbac72): 10 logprob prompts, 16 sampling prompts\n") {
		t.Errorf("got %+v", got)
	}
	got := vmxIn(t, dir, "probes", "--json")
	set, err := vmx.ParseProbeSet([]byte(got.stdout))
	if err != nil || set.Hash() != vmx.BuiltinProbes.Hash() {
		t.Errorf("%v: hash %s", err, set.Hash())
	}
}

func TestUsage(t *testing.T) {
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "x.json"), []byte("{}"), 0o644); err != nil {
		t.Fatal(err)
	}
	at := []string{"snapshot", "--model", "m", "--base-url", "http://127.0.0.1:1"}
	for _, c := range []struct {
		args   []string
		status int
		want   string
	}{
		{nil, 0, "vmx update [--check]"},
		{[]string{"help"}, 0, "vmx compare <a.json> <b.json>"},
		{[]string{"--version"}, 0, vmx.Version + "\n"},
		{[]string{"version"}, 0, vmx.Version + "\n"},
		{[]string{"frobnicate"}, 3, "unknown command frobnicate"},
		{[]string{"snapshot"}, 3, "needs --base-url and --model"},
		{[]string{"snapshot", "--model", "m", "--base-url", "localhost:8000"}, 3, "not an http(s) URL"},
		{[]string{"snapshot", "--model"}, 3, "--model needs a value"},
		{[]string{"snapshot", "--model", "--base-url"}, 3, "--model needs a value"},
		{append(at, "--api", "x"), 3, "--api must be"},
		{append(at, "--method", "x"), 3, "--method must be"},
		{append(at, "--api", "anthropic", "--method", "both"), 3, "reports no logprobs"},
		{append(at, "--extra-body", "{"), 3, "--extra-body is not JSON"},
		{append(at, "--extra-body", "[]"), 3, "--extra-body must be a JSON object"},
		{append(at, "--samples", "0"), 3, "--samples must be a number of at least 1"},
		{append(at, "--samples", "1.5"), 3, "--samples must be a whole number"},
		{append(at, "--concurrency", "x"), 3, "--concurrency must be a number"},
		{append(at, "--temperature=-1"), 3, "--temperature must be a number of at least 0"},
		{append(at, "--alpha", "NaN"), 3, "--alpha must be a number"},
		{append(at, "--probes", "x.json"), 3, `x.json: probe set: "id"`},
		{append(at, "--against", "x.json"), 3, "x.json: not a vmx snapshot"},
		{append(at, "--against", "gone.json"), 3, "gone.json"},
		{append(at, "stray"), 3, "unexpected argument stray"},
		{append(at, "--json"), 3, "unknown option --json"},
		{append(at, "-x"), 3, "unknown option -x"},
		{[]string{"compare", "x.json"}, 3, "compare needs two snapshot files"},
		{[]string{"compare", "x.json", "x.json"}, 3, "x.json: not a vmx snapshot"},
		{[]string{"compare", "x.json", "x.json", "x.json"}, 3, "unexpected argument"},
		{[]string{"compare", "--json=yes", "x.json", "x.json"}, 3, "--json takes no value"},
	} {
		got := vmxIn(t, dir, c.args...)
		if got.status != c.status || !strings.Contains(got.stdout+got.stderr, c.want) {
			t.Errorf("vmx %v: %+v", c.args, got)
		}
	}
}
