# VerifyMaxxing (vmx)

Tell whether a model endpoint serves what it says, and whether it still serves what it served before.
Part of the [LocalMaxxing](https://www.localmaxxing.com) tools, next to
[lmx](https://github.com/LottoLottoLotto/localmaxxing-cli),
[emx](https://github.com/LottoLottoLotto/endpointmaxxing) (`emx verify` runs the same checks natively across local and mesh replicas), and
[ttmx](https://github.com/LottoLottoLotto/ttmaxxing).

`vmx snapshot` asks an endpoint a fixed set of prompts and saves a fingerprint of the answers to a
file. `vmx compare` takes two fingerprints and says whether they come from the same model served
the same way. Use it to compare:

- one API model over time ("is the model I call today the one I called in August?");
- two providers of the same open model ("is this host serving the full weights or a smaller quant?");
- a host against a reference you run yourself.

It works with OpenAI-style chat completion endpoints (OpenAI, OpenRouter, vLLM, llama.cpp, SGLang, ttmx and most
hosted or local servers) and with Anthropic's Messages API.

## How it works

| Method | Needs | What it compares | Strength |
|---|---|---|---|
| `logprobs` | An endpoint that reports token logprobs | Greedy answers to 10 prompts, each asked twice: the tokens chosen and the logprobs of their top alternatives, over the first 32 tokens | Separates the same weights from another quantization with 20 requests |
| `sample` | Nothing special | 16 prompts with one short answer each ("invent a name for a pet dragon"), sampled many times; a permutation test on the answer distributions | Works on any API; needs hundreds of requests and sees only shifts large enough for the sample size |

`--method auto` (the default) uses logprobs when the endpoint reports them and sampling otherwise.
Anthropic's API reports no logprobs, so it is always sampled.

**Logprobs.** The same weights choose the same tokens and report nearly the same logprobs. Another
quantization shifts the logprobs and soon picks a different token. Measured, as the mean |Δlogprob| and
the share of prompts whose answers diverged:

| Compared | Mean \|Δlogprob\| | Diverged |
|---|---|---|
| **Identical weights** | | |
| The same server, in the same cache state | 0.000 | 0% |
| Qwen3-0.6B Q8_0 on two machines | about 0.10 | 0% |
| Qwen3-4B Q4_K_M: a prompt computed fresh against the same prompt from the engine's prompt cache | 0.02 to 0.30 | 0% |
| Qwen3-4B Q4_K_M on a CPU-only server against a GPU-assisted one | 0.23 | 10% |
| **Different weights** | | |
| Qwen3-0.6B Q8_0 against Q6_K | about 0.30 | 18% |
| Qwen3-4B Q8_0 against Q4_K_M | 0.71 to 0.78 | 60% |
| Qwen3-0.6B Q8_0 against Q4_K_M | about 0.6 | 68% |
| Qwen3-4B Q4_K_M against Q2_K | 2.8 to 3.1 | 100% |
| Another model | n/a | 100% |

The defaults call two snapshots the same at a mean of at most 0.35 with at most 25% diverged. That passes
every case of identical weights above and catches Q8 against Q4 and anything coarser. A near-lossless
step (Q8 to Q6) falls inside the noise of running one file on different backends and is not told apart.
The thresholds are a starting point: compare two snapshots of an endpoint you trust to see its own
noise, and set `--max-score` and `--max-diverged` to match.

Each logprob prompt is asked twice because an engine with a prompt cache does not compute a prompt it
has seen before exactly as it computes a new one (the "fresh against cache" row). The second ask is
answered from the cache, so two snapshots of identical weights on one setup always share a pair of
answers in the same state, and compare at exactly 0. A prompt is compared on the pair that agrees best.

**Sampling.** A model's answers to "name one colour" follow a distribution of its own. The statistic is
the mean, over the prompts, of the total variation distance between the two sides' answer distributions.
Its distribution when both sides come from one source is found by shuffling each prompt's answers between
the sides, so the p-value needs no calibration. A p-value at or below `--alpha` (default 0.001) is a
difference.

## Install

**Release binary** (Linux and macOS, x64 and arm64):

```
curl -fsSL https://github.com/LottoLottoLotto/verifymaxxing/releases/latest/download/install.sh | sh
```

**Windows** (x64, PowerShell):

```
irm https://github.com/LottoLottoLotto/verifymaxxing/releases/latest/download/install.ps1 | iex
```

The scripts check the download against the release's `checksums.txt` and install `vmx` to `~/.local/bin`
(`%LOCALAPPDATA%\Programs\vmx` on Windows); set `VMX_INSTALL_DIR` to put it elsewhere and `VMX_VERSION`
(e.g. `v0.3.0`) to pin a release. The binaries are also attached to each
[GitHub release](https://github.com/LottoLottoLotto/verifymaxxing/releases) for manual download.

**From source** (Go 1.26 or later, no other dependencies):

```
git clone https://github.com/LottoLottoLotto/verifymaxxing && cd verifymaxxing
go build ./cmd/vmx
```

That gives `./vmx`. Or, without a checkout:

```
go install github.com/LottoLottoLotto/verifymaxxing/cmd/vmx@latest
```

vmx was a Node program up to v0.2.0; since v0.3.0 it is written in Go. Snapshots, probe
sets and p-values are the same in both, so older snapshots keep comparing.

### Updating

```
vmx update            # install the latest release, if newer (SHA-256 verified)
vmx update --check    # only report: exit 0 up to date, 1 update available
vmx update --version v0.2.0   # install a specific release (also a downgrade)
```

A release binary replaces itself in place. A binary inside a source checkout is updated with
`git pull --ff-only` and `go build` instead, and `--check` reports how many commits it is behind. A source
checkout from the Node versions has to be set up again as above. Set `GITHUB_TOKEN` to raise the GitHub API
rate limit.

## Use

The API key is read from an environment variable and never written to a snapshot.

```
# An OpenAI-style endpoint (key in $OPENAI_API_KEY, or name another variable with --key-env)
vmx snapshot --base-url https://api.openai.com/v1 --model <model> -o openai-2026-11-30.json

# Anthropic (key in $ANTHROPIC_API_KEY)
vmx snapshot --base-url https://api.anthropic.com --model <model> -o claude-2026-11-30.json

# A local or rented server
vmx snapshot --base-url http://127.0.0.1:8000/v1 --model my-model --method both

# Check an endpoint against a reference snapshot and stop early if a difference is already proven
vmx snapshot --base-url http://127.0.0.1:8000/v1 --model my-model --against ref.json -o check.json

# Compare two snapshots
vmx compare claude-2026-08-13.json claude-2026-11-30.json
```

`compare` exits with 0 for "same" or "no difference detected", 1 for "different", 2 for "inconclusive"
and 3 for an error, so it can gate a script. `--json` prints the full report.

### Watching a model over time

A snapshot can only be compared with another snapshot. To find out later whether a model changed, take
snapshots now, on a schedule, and keep the files:

```
0 6 * * 1  cd ~/verifymaxxing && vmx snapshot --base-url https://api.anthropic.com --model <model> --samples 100
```

Snapshots go to `snapshots/<model>-<date>-<time>.json` by default.

### Options that matter

- `--samples <n>`: samples per sampling prompt (default 40). More samples see smaller changes: 40 finds a
  clearly different model, a few hundred are needed for a subtle one.
- `--against <ref.json>`: check sequentially against an existing reference snapshot and stop early once a
  difference is already proven. With logprobs, stops deterministically as soon as diverged prompts exceed
  `⌊N · maxDiverged⌋` (3 of 10 prompts, or 6 requests instead of 20). With sampling, evaluates doubling
  stages (`10 → 20 → 40`) under an alpha-spending schedule whose stage thresholds sum to `--alpha`
  (default 0.001), catching a swapped model at 10 samples per prompt while keeping the overall false-alarm
  rate at or below `--alpha`.
- `--sampling-max-tokens <n>`: token limit of a sampled answer (default 512). The answers are a word or
  two; the room is for reasoning models, which think before answering.
- `--temperature <t>`: sampling temperature. By default none is sent and the endpoint's own applies, since
  some models accept no other.
- `--concurrency <n>`: requests at once (default 4). Rate limits and server errors are retried.
- `--extra-body <json>`: fields added to every request (see "Through an aggregator" below).

Two snapshots are compared only where they were taken the same way: the same probe set, and per method
the same settings.

## Reading a result

```
A  Inkling TT build, run 1: inkling-2-mini at https://…, 2026-11-30 06:02 UTC
B  Inkling original weights: inkling-2-mini at https://…, 2026-11-30 06:03 UTC

DIFFERENT: both sides read the same input and answer differently, so the model or how it is run differs.

Input: the same prompt tokens on all 10 prompts: neither side adds a system prompt or uses another template.

Logprobs (different): 10 prompts compared
  mean |Δlogprob| 0.762  (same weights: at most 0.35)
  diverged prompts 30%  (same weights: at most 25%)
```

- **SAME** (logprobs agree) is strong evidence of the same weights.
- **NO DIFFERENCE DETECTED** (sampling only) means no shift showed at this number of samples. It is not
  proof that nothing changed.
- **DIFFERENT** means the endpoint does not behave as the other snapshot's did. The `Input` line says
  whether that can be put down to the model.

## Like for like: the input check

A provider that adds or changes a system prompt changes the answers without touching the model. To tell
the two apart, a snapshot records the prompt tokens the endpoint says it read for each request
(`usage.prompt_tokens`, or Anthropic's `usage.input_tokens`): the request as the model saw it, with
whatever the endpoint put around it. `compare` reports one of:

| Input | Meaning |
|---|---|
| The same prompt tokens on every prompt | Both sides read the same input. A difference in the answers comes from the model or how it is run. |
| One side read N more tokens on every prompt | A system prompt was added, or the chat template differs. The answers may differ for that reason alone. |
| The counts differ by varying amounts | Another tokenizer: not the same model family. |
| Not known | An endpoint did not state its prompt tokens. |

`--json` gives this as `input.kind` (`same`, `prefix`, `varies`, `unknown`), for scripts that should only
raise an alarm on a like-for-like difference.

Limits: the counts are the endpoint's own statement, and a system prompt replaced by another of exactly
the same length would not show.

Engines also differ in what they report, for the same weights. Chat-template control tokens
(`<|message_model|>`, `<think>`) that one engine lists among an answer's tokens and another hides are
left out before the answers are compared.

## Through an aggregator, or through a coding tool

Anything between you and the model is part of what gets fingerprinted. Two cases matter.

**An aggregator (OpenRouter and the like)** may send one model name to several providers, which can
run different precisions. A fingerprint that mixes them is of no use, so pin one provider:

```
vmx snapshot --base-url https://openrouter.ai/api/v1 --model <vendor/model> \
  --extra-body '{"provider":{"only":["<provider>"],"allow_fallbacks":false}}'
```

The extra fields are kept in the snapshot. When responses name the provider that answered (OpenRouter's
`provider`), that is recorded too: `snapshot` warns when more than one answered, and `compare` points
out when the providers differ. Take one snapshot per provider to compare providers of the same model.

**A coding tool or chat app** adds its own context to every request, and that changes the answers. Sampled
through one coding tool with the tool's own system prompt replaced and no tools enabled, each request
still carried a block of harness rules, the operating system's version, the working folder and the day's
date. Changing only the folder name in that context moved one model's answer to "name one city" from
Tokyo in 16 of 30 samples to Kyoto in 27 of 30, and the comparison came out different (p = 0.0004). The
input check caught it, because the folder name changed the token count. It would not catch the date,
which changes every day at the same length. So a snapshot taken through such a tool can show a model
swapped for another, but two of them taken on different days are not like for like. To watch a model
over time, call the API directly, with a key.

## What a difference can mean

The tool sees behaviour, not weights. All of these change a fingerprint:

- other weights: a new model version, a fine-tune, another quantization or numeric precision;
- another engine or machine for the same weights (usually small: see the calibration);
- a changed system prompt or chat template (shown by the input check);
- a changed default temperature or other sampling default on the provider's side (changes sampled
  answers; greedy logprobs are not affected);
- a provider routing requests to several different backends.

For a hosted API model, a like-for-like "different" therefore means "what I get from this API changed",
which is what matters to a user, but not necessarily "the weights were swapped". A reported model name or
system fingerprint that changed between snapshots is pointed out, as a cheap first hint.

## Checked against real endpoints

Five snapshots of live endpoints (30 November 2026), each compared with the first:

| Compared with a Tenstorrent mixed-precision build of Inkling-2-Mini | Verdict | Input | Mean \|Δlogprob\| | Diverged |
|---|---|---|---|---|
| The same endpoint again | Same | same | 0.000 | 0% |
| The same endpoint behind a proxy that adds a 35-token system prompt | Different, not like for like | 35 more tokens on every prompt | 1.324 | 90% |
| The same model at its original precision, on another host and engine | Different | same | 0.762 | 30% |
| Another model (Qwen3.8-27B) | Different | counts vary | n/a | 100% |

Quantizations of one model (Qwen3-4B, llama.cpp, one machine, thinking off), compared by sampling alone.
Each cell is 20 comparisons on random subsets of 100 samples per prompt, and gives how many were called
different:

| Compared | 10 samples per prompt | 20 | 40 |
|---|---|---|---|
| Q8_0 with itself | 0 of 20 | 0 of 20 | 0 of 20 |
| Q4_K_M with itself | 0 of 20 | 0 of 20 | 0 of 20 |
| Q8_0 against Q4_K_M | 20 of 20 | 20 of 20 | 20 of 20 |
| Q4_K_M against Q2_K | 20 of 20 | 20 of 20 | 20 of 20 |

So a host serving Q4 for Q8, or Q2 for Q4, is caught by sampling at 10 samples per prompt (160 short
requests), with no false alarm on the same file. That is one 4B model on one engine; larger models may
move less under the same quantization.

Sampling on other endpoints:

| Compared | Samples per prompt | Result |
|---|---|---|
| Claude Opus 5.5 with itself | 20 | No difference (p = 0.74); 14 of the 16 prompts able to show a shift |
| Claude Opus 5.5 with Claude Opus 4.8 (earlier 12-prompt set) | 30 | Different (p = 0.0002): six prompts had a different usual answer |
| Inkling-2-Mini (Tenstorrent build) with itself | 40 | No difference (p = 0.71) |
| Inkling-2-Mini, Tenstorrent build with original precision | 40 | Not separated (p = 0.015) |

Sampling tells one model from another, and one quantization from a much coarser one, easily. It did not
separate the two Inkling builds, whose sampled answers are effectively the same, although their logprobs
differ about as much as Q8 and Q4 do. The Claude snapshots were taken through a coding tool, with the
limits described above.

The Anthropic API path itself is covered by tests against the documented request and response shapes; it
has not been run against the live API. Neither has OpenRouter.

## Your own probes

The built-in probe set is public, so a provider that wanted to could recognise it and answer it from
another model. Where that matters, keep a set of your own:

```
vmx probes --json > my-probes.json     # edit the prompts, change "id"
vmx snapshot … --probes my-probes.json
```

A sampling prompt is useful when a model answers it in several ways and some of them often. Measure
before trusting one: sample it 20 times on the models you care about. The built-in set was chosen that
way from 24 candidates, on Claude Opus 5.5, Inkling-2-Mini and Qwen3.8-27B:

- Constrained questions ("name one colour", "flip a coin", "name a day of the week") were answered the
  same way every time by the strongest model. They can show a swapped model and nothing subtler.
- Free invention with no anchor ("make up a word that does not exist") gave 19 different answers in 20
  samples, which shows next to nothing.
- Invention with an anchor ("invent a name for a pet dragon", "a two-word title for a mystery novel")
  gave a few favourites and a tail on all three models. Fourteen of the sixteen built-in prompts are of
  this kind; two constrained ones are kept because their single answer differs from model to model.

`compare` reports how many prompts were able to show a shift, so "no difference detected" can be read
for what it is worth.

## Cost

Logprobs: 20 requests of up to 64 tokens (as few as 6 requests with `--against` when an endpoint already
diverges on the first 3 prompts, ~9 s total on a Tenstorrent Blackhole P150a `ttmx` build of Qwen4-35B-A3B).
Sampling at the default 40 samples: 640 requests of a few tokens each for an ordinary model, around a hundred
tokens each for a reasoning model (as few as 160 requests with `--against` when early-stopped at 10 samples
per prompt).

## Origin

The logprob comparison and its calibration come from the weights checks of
[LocalMaxxing](https://www.localmaxxing.com) rentals, which catch hosts that advertise one model and
serve a cheaper quant.

## Development

```
go test ./...
```

The root package is the library (`TakeSnapshot`, `CompareSnapshots` and the statistics under them), which
other Go programs can import; `cmd/vmx` is the command line. `testdata/golden.json` holds inputs and results
of v0.2.0, the last Node version: the tests require every one to be reproduced exactly.

To release, set `Version` in `snapshot.go`, then push a tag of the same version, such as `v0.3.0`.
