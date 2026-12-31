// Command vmx fingerprints what a model endpoint serves, and compares fingerprints.
package main

import (
	"context"
	"errors"
	"fmt"
	"net/url"
	"os"
	"os/exec"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"time"

	vmx "github.com/LottoLottoLotto/verifymaxxing"
	"github.com/LottoLottoLotto/verifymaxxing/internal/update"
)

const usage = `verifymaxxing ` + vmx.Version + `: fingerprint what a model endpoint serves, and compare fingerprints.

  vmx snapshot --base-url <url> --model <name> [options]
      --api openai|anthropic   API style (default: anthropic for api.anthropic.com, otherwise openai)
      --key-env <NAME>         environment variable holding the API key
                               (default: OPENAI_API_KEY or ANTHROPIC_API_KEY)
      --extra-body <json>      fields added to every request, e.g. to pin a provider on OpenRouter:
                               '{"provider":{"only":["anthropic"],"allow_fallbacks":false}}'
      --method auto|logprobs|sample|both
                               auto (default): logprobs when the endpoint reports them, otherwise sampling
      --samples <n>            samples per sampling prompt (default 40)
      --temperature <t>        sampling temperature (default: the endpoint's own)
      --sampling-max-tokens <n>
                               token limit of a sampled answer (default 512: room for a reasoning
                               model to think before its one-word answer)
      --against <ref.json>     compare sequentially against a reference snapshot and early-stop when
                               a difference is already statistically proven (alpha-spending bound)
      --alpha <p>              significance threshold for --against early-stopping (default 0.001)
      --concurrency <n>        requests at once (default 4)
      --probes <file>          your own probe set (default: the built-in one)
      --label <text>           a note kept in the snapshot
      -o, --out <file>         where to write it (default: snapshots/<model>-<time>.json)

  vmx compare <a.json> <b.json> [--json] [--alpha <p>] [--max-score <x>] [--max-diverged <x>]
      Exit status: 0 same or no difference detected, 1 different, 2 inconclusive, 3 error.

  vmx probes [--json]   show the built-in probe set (--json: as a file to start your own from)

  vmx update [--check] [--version <tag>] [--force] [--json]
      Replace this vmx binary with the latest GitHub release (SHA-256 verified), or, for a binary
      inside a source checkout, run git pull --ff-only and go build.
      --check    only report whether an update is available (exit 0 up to date, 1 update available)
      --version  install a specific release tag, e.g. v0.2.0 (also a downgrade)
      --force    reinstall even when already up to date
`

// Exit statuses.
const (
	exitOK           = 0
	exitDifferent    = 1
	exitUpdate       = 1
	exitInconclusive = 2
	exitError        = 3
)

type usageError string

func (e usageError) Error() string { return string(e) }

func warn(format string, args ...any) { fmt.Fprintf(os.Stderr, format+"\n", args...) }

func readSnapshot(path string) (*vmx.Snapshot, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	snapshot, err := vmx.ParseSnapshot(data)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return snapshot, nil
}

func printJSON(value any) error {
	data, err := vmx.Stringify(value, true)
	if err != nil {
		return err
	}
	_, err = fmt.Printf("%s\n", data)
	return err
}

// snapshotRequest reads the options of vmx snapshot.
func snapshotRequest(args []string) (endpoint vmx.Endpoint, probes vmx.ProbeSet, settings vmx.SnapshotOptions, out string, err error) {
	fail := func(err error) (vmx.Endpoint, vmx.ProbeSet, vmx.SnapshotOptions, string, error) {
		return vmx.Endpoint{}, vmx.ProbeSet{}, vmx.SnapshotOptions{}, "", err
	}
	o, err := parseOptions(args, []string{
		"base-url", "model", "api", "key-env", "extra-body", "method", "samples", "temperature",
		"sampling-max-tokens", "against", "alpha", "concurrency", "probes", "label", "out",
	}, nil, 0)
	if err != nil {
		return fail(err)
	}
	endpoint = vmx.Endpoint{API: vmx.API(o.values["api"]), BaseURL: o.values["base-url"], Model: o.values["model"]}
	if endpoint.BaseURL == "" || endpoint.Model == "" {
		return fail(usageError("snapshot needs --base-url and --model"))
	}
	base, err := url.Parse(endpoint.BaseURL)
	if err != nil || base.Host == "" || base.Scheme != "http" && base.Scheme != "https" {
		return fail(usageError("--base-url is not an http(s) URL: " + endpoint.BaseURL))
	}
	if endpoint.API == "" {
		endpoint.API = vmx.OpenAI
		if strings.EqualFold(base.Hostname(), "api.anthropic.com") {
			endpoint.API = vmx.Anthropic
		}
	}
	if endpoint.API != vmx.OpenAI && endpoint.API != vmx.Anthropic {
		return fail(usageError("--api must be openai or anthropic"))
	}
	settings.Method = vmx.Auto
	if method, ok := o.values["method"]; ok {
		settings.Method = vmx.Method(method)
	}
	if !slices.Contains([]vmx.Method{vmx.Auto, vmx.ByLogprobs, vmx.BySampling, vmx.ByBoth}, settings.Method) {
		return fail(usageError("--method must be auto, logprobs, sample or both"))
	}
	if endpoint.API == vmx.Anthropic && (settings.Method == vmx.ByLogprobs || settings.Method == vmx.ByBoth) {
		return fail(usageError("the Anthropic API reports no logprobs; use --method sample"))
	}

	if text, ok := o.values["extra-body"]; ok {
		value, err := vmx.ParseJSON([]byte(text))
		if err != nil {
			return fail(usageError("--extra-body is not JSON"))
		}
		if endpoint.ExtraBody, ok = value.(*vmx.Object); !ok {
			return fail(usageError("--extra-body must be a JSON object"))
		}
	}
	probes = vmx.BuiltinProbes
	if path := o.values["probes"]; path != "" {
		data, err := os.ReadFile(path)
		if err != nil {
			return fail(err)
		}
		if probes, err = vmx.ParseProbeSet(data); err != nil {
			return fail(fmt.Errorf("%s: %w", path, err))
		}
	}
	if path := o.values["against"]; path != "" {
		if settings.Against, err = readSnapshot(path); err != nil {
			return fail(err)
		}
	}
	if settings.Samples, err = o.count("samples"); err != nil {
		return fail(err)
	}
	if settings.SamplingMaxTokens, err = o.count("sampling-max-tokens"); err != nil {
		return fail(err)
	}
	if settings.Concurrency, err = o.count("concurrency"); err != nil {
		return fail(err)
	}
	if settings.SamplingTemperature, err = o.number("temperature", 0); err != nil {
		return fail(err)
	}
	if settings.Alpha, err = o.number("alpha", 0); err != nil {
		return fail(err)
	}
	settings.Label = o.values["label"]

	keyEnv := o.values["key-env"]
	if keyEnv == "" {
		keyEnv = "OPENAI_API_KEY"
		if endpoint.API == vmx.Anthropic {
			keyEnv = "ANTHROPIC_API_KEY"
		}
	}
	if endpoint.APIKey = os.Getenv(keyEnv); endpoint.APIKey == "" {
		warn("No API key in $%s; sending requests without one.", keyEnv)
	}
	return endpoint, probes, settings, o.values["out"], nil
}

var unsafeInFileName = regexp.MustCompile(`[^A-Za-z0-9._-]+`)

func snapshotCommand(ctx context.Context, args []string) (int, error) {
	endpoint, probes, settings, out, err := snapshotRequest(args)
	if err != nil {
		return exitError, err
	}
	stderr, err := os.Stderr.Stat()
	terminal := err == nil && stderr.Mode()&os.ModeCharDevice != 0
	settings.OnProgress = func(done, total int) {
		if terminal {
			fmt.Fprintf(os.Stderr, "\r%d/%d requests", done, total)
		} else if done == total || done%50 == 0 {
			warn("%d/%d requests", done, total)
		}
	}
	var reasons []string // in the order they first came up
	failures := map[string]int{}
	settings.OnFailure = func(err error) {
		reason := err.Error()
		if runes := []rune(reason); len(runes) > 120 {
			reason = string(runes[:120])
		}
		if failures[reason] == 0 {
			reasons = append(reasons, reason)
		}
		failures[reason]++
	}
	snapshot, err := vmx.TakeSnapshot(ctx, endpoint, probes, settings)
	if terminal {
		warn("")
	}
	if err != nil {
		return exitError, err
	}

	if out == "" {
		created, err := time.Parse(time.RFC3339, snapshot.CreatedAt)
		if err != nil {
			return exitError, err
		}
		out = "snapshots/" + unsafeInFileName.ReplaceAllString(endpoint.Model, "_") + "-" + created.Format("20060102-1504") + ".json"
	}
	data, err := vmx.Stringify(snapshot, true)
	if err != nil {
		return exitError, err
	}
	if err := os.MkdirAll(filepath.Dir(out), 0o755); err != nil {
		return exitError, err
	}
	if err := os.WriteFile(out, append(data, '\n'), 0o644); err != nil {
		return exitError, err
	}

	var parts []string
	if l := snapshot.Logprobs; l != nil {
		answered := 0
		for _, answer := range l.Answers {
			if answer != nil {
				answered++
			}
		}
		part := fmt.Sprintf("%d/%d prompts with logprobs", answered, len(l.Answers))
		if l.EarlyStoppedAt > 0 {
			part += fmt.Sprintf(" (early-stopped at %d prompts)", l.EarlyStoppedAt)
		}
		parts = append(parts, part)
	}
	if s := snapshot.Sampling; s != nil {
		answered := 0
		for _, answers := range s.Answers {
			answered += len(answers)
		}
		part := fmt.Sprintf("%d sampled answers", answered)
		if s.EarlyStoppedAt > 0 {
			part += fmt.Sprintf(" (early-stopped at %d samples/prompt)", s.EarlyStoppedAt)
		}
		parts = append(parts, part)
		if responses := answered + s.Empty; float64(s.Empty) > 0.2*float64(responses) {
			warn("Warning: %d of %d responses had no answer text and are left out. A reasoning model may have run out of tokens while thinking: raise --sampling-max-tokens.", s.Empty, responses)
		}
		if s.Failed > 0 {
			parts = append(parts, fmt.Sprintf("%d requests failed", s.Failed))
		}
	}
	for _, reason := range reasons {
		warn("%d failed: %s", failures[reason], reason)
	}
	fmt.Printf("%s: %s\n", out, strings.Join(parts, ", "))
	if models := snapshot.Reported.Models.Keys(); len(models) > 0 {
		fmt.Printf("Model stated by the endpoint: %s\n", strings.Join(models, ", "))
	}
	if providers := snapshot.Reported.Providers.Keys(); len(providers) > 0 {
		fmt.Printf("Upstream provider: %s\n", strings.Join(providers, ", "))
		if len(providers) > 1 {
			warn("Warning: several upstream providers answered, so this fingerprint mixes them. Pin one with --extra-body.")
		}
	}
	return exitOK, nil
}

func compareCommand(args []string) (int, error) {
	o, err := parseOptions(args, []string{"alpha", "max-score", "max-diverged"}, []string{"json"}, 2)
	if err != nil {
		return exitError, err
	}
	if len(o.positionals) != 2 {
		return exitError, usageError("compare needs two snapshot files")
	}
	alpha, err := o.number("alpha", 0)
	if err != nil {
		return exitError, err
	}
	thresholds := vmx.DefaultThresholds
	for name, into := range map[string]*float64{"max-score": &thresholds.MaxScore, "max-diverged": &thresholds.MaxDiverged} {
		value, err := o.number(name, 0)
		if err != nil {
			return exitError, err
		}
		if value != nil {
			*into = *value
		}
	}
	a, err := readSnapshot(o.positionals[0])
	if err != nil {
		return exitError, err
	}
	b, err := readSnapshot(o.positionals[1])
	if err != nil {
		return exitError, err
	}
	report, err := vmx.CompareSnapshots(a, b, vmx.CompareOptions{Thresholds: &thresholds, Alpha: alpha})
	if err != nil {
		return exitError, err
	}
	if o.flags["json"] {
		if err := printJSON(report); err != nil {
			return exitError, err
		}
	} else {
		fmt.Println(report.Text(a, b))
	}
	return map[vmx.Verdict]int{vmx.Same: exitOK, vmx.Different: exitDifferent, vmx.Inconclusive: exitInconclusive}[report.Verdict], nil
}

func probesCommand(args []string) (int, error) {
	o, err := parseOptions(args, nil, []string{"json"}, 0)
	if err != nil {
		return exitError, err
	}
	probes := vmx.BuiltinProbes
	if o.flags["json"] {
		return exitOK, printJSON(probes)
	}
	fmt.Printf("%s (hash %s): %d logprob prompts, %d sampling prompts\n", probes.ID, probes.Hash(), len(probes.Logprobs), len(probes.Sampling))
	show := func(name string, prompts [][]vmx.Message) {
		fmt.Printf("\n%s:\n", name)
		for i, messages := range prompts {
			fmt.Printf("  %d. %s\n", i+1, messages[len(messages)-1].Content)
		}
	}
	show("logprobs", probes.Logprobs)
	show("sampling", probes.Sampling)
	return exitOK, nil
}

// updateReport is what vmx update --json prints.
type updateReport struct {
	Mode            string `json:"mode"`
	Path            string `json:"path"`
	Version         string `json:"version,omitempty"`
	Current         string `json:"current,omitempty"`
	Previous        string `json:"previous,omitempty"`
	Latest          string `json:"latest,omitempty"`
	Target          string `json:"target,omitempty"`
	CommitsBehind   *int   `json:"commitsBehind,omitempty"`
	UpdateAvailable *bool  `json:"updateAvailable,omitempty"`
	Updated         *bool  `json:"updated,omitempty"`
}

func updateCommand(ctx context.Context, args []string) (int, error) {
	o, err := parseOptions(args, []string{"version"}, []string{"check", "force", "json"}, 0)
	if err != nil {
		return exitError, err
	}
	env, err := update.DefaultEnv()
	if err != nil {
		return exitError, err
	}
	say := func(status int, report updateReport, format string, args ...any) (int, error) {
		if o.flags["json"] {
			return status, printJSON(report)
		}
		fmt.Printf(format+"\n", args...)
		return status, nil
	}
	available := func(yes bool) int {
		if yes {
			return exitUpdate
		}
		return exitOK
	}

	if root := update.SourceRoot(env.Path); root != "" {
		if o.values["version"] != "" {
			return exitError, usageError("--version applies to release binaries; in a source checkout use git checkout <tag>")
		}
		report := updateReport{Mode: "source", Path: root}
		if o.flags["check"] {
			behind, err := update.CommitsBehind(ctx, root)
			if err != nil {
				return exitError, err
			}
			report.Version, report.CommitsBehind, report.UpdateAvailable = vmx.Version, &behind, new(behind > 0)
			if behind > 0 {
				return say(available(true), report, "vmx %s (source checkout at %s) is %d commit(s) behind; run vmx update", vmx.Version, root, behind)
			}
			return say(available(false), report, "vmx %s (source checkout at %s) is up to date", vmx.Version, root)
		}
		if err := update.Source(ctx, root, env.Path, os.Stderr); err != nil {
			return exitError, err
		}
		report.Updated = new(true)
		return say(exitOK, report, "Updated the source checkout at %s", root)
	}

	plan, err := env.NewPlan(ctx, vmx.Version, o.values["version"], o.flags["force"])
	if err != nil {
		return exitError, err
	}
	report := updateReport{Mode: "binary", Path: plan.Path}
	if o.flags["check"] {
		report.Current, report.Latest, report.UpdateAvailable = vmx.Version, plan.Target, &plan.Needed
		if plan.Needed {
			return say(available(true), report, "vmx %s -> %s is available; run vmx update", vmx.Version, plan.Target)
		}
		return say(available(false), report, "vmx %s is up to date (latest release %s)", vmx.Version, plan.Target)
	}
	if !plan.Needed {
		report.Current, report.Latest, report.Updated = vmx.Version, plan.Target, new(false)
		return say(exitOK, report, "vmx %s is up to date (latest release %s); --force reinstalls", vmx.Version, plan.Target)
	}
	warn("Downloading %s/%s", plan.URL, plan.Asset)
	if err := env.Install(ctx, plan); err != nil {
		return exitError, err
	}
	status, installed := exitOK, ""
	if output, err := exec.CommandContext(ctx, plan.Path, "--version").Output(); err == nil {
		installed = strings.TrimSpace(string(output))
	} else {
		status, installed = exitError, "unknown (the new binary did not run)"
	}
	report.Previous, report.Version, report.Target, report.Updated = vmx.Version, installed, plan.Target, new(true)
	return say(status, report, "Updated vmx %s -> %s at %s (SHA-256 verified)", vmx.Version, installed, plan.Path)
}

func run(ctx context.Context, args []string) (int, error) {
	command := "help"
	if len(args) > 0 {
		command, args = args[0], args[1:]
	}
	switch command {
	case "snapshot":
		return snapshotCommand(ctx, args)
	case "compare":
		return compareCommand(args)
	case "probes":
		return probesCommand(args)
	case "update":
		return updateCommand(ctx, args)
	case "version", "--version":
		fmt.Println(vmx.Version)
		return exitOK, nil
	case "help", "--help":
		fmt.Print(usage + "\n")
		return exitOK, nil
	}
	fmt.Print(usage + "\n")
	return exitError, errors.New("unknown command " + command)
}

func main() {
	update.RemoveOld()
	status, err := run(context.Background(), os.Args[1:])
	if err != nil {
		warn("vmx: %v", err)
	}
	os.Exit(status)
}
