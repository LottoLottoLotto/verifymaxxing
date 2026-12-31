#!/usr/bin/env node
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { dirname } from 'node:path'
import { parseArgs } from 'node:util'
import { compareSnapshots, formatReport } from './compare.js'
import { DEFAULT_THRESHOLDS } from './logprobs.js'
import { BUILTIN_PROBES, parseProbeSet, probeSetHash, type ProbeSet } from './probes.js'
import type { ApiKind, Endpoint } from './providers.js'
import { parseSnapshot, takeSnapshot, VERSION, type Method, type Snapshot } from './snapshot.js'
import { cleanupOld, defaultEnv, installBinary, planUpdate, updateSource } from './update.js'
import { spawnSync } from 'node:child_process'

const USAGE = `verifymaxxing ${VERSION}: fingerprint what a model endpoint serves, and compare fingerprints.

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
      Replace this vmx binary with the latest GitHub release (SHA-256 verified), or, in a source
      checkout, run git pull --ff-only, npm ci and npm run build.
      --check    only report whether an update is available (exit 0 up to date, 1 update available)
      --version  install a specific release tag, e.g. v0.2.0 (also a downgrade)
      --force    reinstall even when already up to date
`

class UsageError extends Error {}

async function readJson(path: string): Promise<unknown> {
  let text: string
  try {
    text = await readFile(path, 'utf8')
  } catch {
    throw new UsageError(`cannot read ${path}`)
  }
  try {
    return JSON.parse(text)
  } catch {
    throw new UsageError(`${path} is not JSON`)
  }
}

function numberOption(value: string | undefined, name: string, min: number): number | undefined {
  if (value === undefined) return undefined
  const parsed = Number(value)
  if (!Number.isFinite(parsed) || parsed < min) throw new UsageError(`--${name} must be a number of at least ${min}`)
  return parsed
}

async function snapshotCommand(argv: string[]): Promise<number> {
  const { values } = parseArgs({
    args: argv,
    options: {
      'base-url': { type: 'string' },
      model: { type: 'string' },
      api: { type: 'string' },
      'key-env': { type: 'string' },
      'extra-body': { type: 'string' },
      method: { type: 'string', default: 'auto' },
      samples: { type: 'string' },
      temperature: { type: 'string' },
      'sampling-max-tokens': { type: 'string' },
      against: { type: 'string' },
      alpha: { type: 'string' },
      concurrency: { type: 'string' },
      probes: { type: 'string' },
      label: { type: 'string' },
      out: { type: 'string', short: 'o' },
    },
  })
  const baseUrl = values['base-url']
  if (!baseUrl || !values.model) throw new UsageError('snapshot needs --base-url and --model')
  let host: string
  try {
    host = new URL(baseUrl).host
  } catch {
    throw new UsageError(`--base-url is not a URL: ${baseUrl}`)
  }
  const api = (values.api ?? (host === 'api.anthropic.com' ? 'anthropic' : 'openai')) as ApiKind
  if (api !== 'openai' && api !== 'anthropic') throw new UsageError('--api must be openai or anthropic')
  const method = values.method as Method
  if (!['auto', 'logprobs', 'sample', 'both'].includes(method)) throw new UsageError('--method must be auto, logprobs, sample or both')
  if (api === 'anthropic' && (method === 'logprobs' || method === 'both')) throw new UsageError('the Anthropic API reports no logprobs; use --method sample')

  const keyEnv = values['key-env'] ?? (api === 'anthropic' ? 'ANTHROPIC_API_KEY' : 'OPENAI_API_KEY')
  const apiKey = process.env[keyEnv] ?? null
  if (!apiKey) console.error(`No API key in $${keyEnv}; sending requests without one.`)

  const probes: ProbeSet = values.probes ? parseProbeSet(await readJson(values.probes)) : BUILTIN_PROBES
  let extraBody: Record<string, unknown> | undefined
  if (values['extra-body'] !== undefined) {
    let parsed: unknown
    try {
      parsed = JSON.parse(values['extra-body'])
    } catch {
      throw new UsageError('--extra-body is not JSON')
    }
    if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) throw new UsageError('--extra-body must be a JSON object')
    extraBody = parsed as Record<string, unknown>
  }
  const endpoint: Endpoint = { api, baseUrl, model: values.model, apiKey, ...(extraBody && { extraBody }) }
  const against = values.against ? parseSnapshot(await readJson(values.against)) : undefined
  const alpha = numberOption(values.alpha, 'alpha', 0)
  const tty = process.stderr.isTTY
  const failures = new Map<string, number>()
  const snapshot = await takeSnapshot(endpoint, probes, {
    method,
    samples: numberOption(values.samples, 'samples', 1),
    samplingTemperature: numberOption(values.temperature, 'temperature', 0) ?? null,
    samplingMaxTokens: numberOption(values['sampling-max-tokens'], 'sampling-max-tokens', 1),
    concurrency: numberOption(values.concurrency, 'concurrency', 1),
    label: values.label ?? null,
    ...(against && { against }),
    ...(alpha !== undefined && { alpha }),
    onProgress: (done, total) => {
      if (tty) process.stderr.write(`\r${done}/${total} requests`)
      else if (done === total || done % 50 === 0) console.error(`${done}/${total} requests`)
    },
    onFailure: (error) => {
      const reason = error.message.slice(0, 120)
      failures.set(reason, (failures.get(reason) ?? 0) + 1)
    },
  })
  if (tty) process.stderr.write('\n')

  const stamp = snapshot.createdAt.slice(0, 16).replace(/[-:]/g, '').replace('T', '-')
  const out = values.out ?? `snapshots/${values.model.replace(/[^A-Za-z0-9._-]+/g, '_')}-${stamp}.json`
  await mkdir(dirname(out), { recursive: true })
  await writeFile(out, JSON.stringify(snapshot, null, 1) + '\n')

  const parts: string[] = []
  if (snapshot.logprobs) {
    const lpStr = `${snapshot.logprobs.answers.filter(a => a !== null).length}/${snapshot.logprobs.answers.length} prompts with logprobs`
    parts.push(snapshot.logprobs.earlyStoppedAt ? `${lpStr} (early-stopped at ${snapshot.logprobs.earlyStoppedAt} prompts)` : lpStr)
  }
  if (snapshot.sampling) {
    const { answers, failed, empty, earlyStoppedAt } = snapshot.sampling
    const answered = answers.flat().length
    parts.push(earlyStoppedAt ? `${answered} sampled answers (early-stopped at ${earlyStoppedAt} samples/prompt)` : `${answered} sampled answers`)
    if (empty > 0.2 * (answered + empty)) {
      console.error(`Warning: ${empty} of ${answered + empty} responses had no answer text and are left out. A reasoning model may have run out of tokens while thinking: raise --sampling-max-tokens.`)
    }
    if (failed > 0) parts.push(`${failed} requests failed`)
  }
  for (const [reason, n] of failures) console.error(`${n} failed: ${reason}`)
  console.log(`${out}: ${parts.join(', ')}`)
  const models = Object.keys(snapshot.reported.models)
  if (models.length > 0) console.log(`Model stated by the endpoint: ${models.join(', ')}`)
  const providers = Object.keys(snapshot.reported.providers ?? {})
  if (providers.length > 0) console.log(`Upstream provider: ${providers.join(', ')}`)
  if (providers.length > 1) console.error('Warning: several upstream providers answered, so this fingerprint mixes them. Pin one with --extra-body.')
  return 0
}

async function compareCommand(argv: string[]): Promise<number> {
  const { values, positionals } = parseArgs({
    args: argv,
    allowPositionals: true,
    options: {
      json: { type: 'boolean', default: false },
      alpha: { type: 'string' },
      'max-score': { type: 'string' },
      'max-diverged': { type: 'string' },
    },
  })
  if (positionals.length !== 2) throw new UsageError('compare needs two snapshot files')
  const [a, b] = await Promise.all(positionals.map(async path => {
    try {
      return parseSnapshot(await readJson(path))
    } catch (err) {
      throw err instanceof UsageError ? err : new UsageError(`${path}: ${err instanceof Error ? err.message : String(err)}`)
    }
  })) as [Snapshot, Snapshot]
  let report
  try {
    report = compareSnapshots(a, b, {
      alpha: numberOption(values.alpha, 'alpha', 0),
      thresholds: {
        maxScore: numberOption(values['max-score'], 'max-score', 0) ?? DEFAULT_THRESHOLDS.maxScore,
        maxDiverged: numberOption(values['max-diverged'], 'max-diverged', 0) ?? DEFAULT_THRESHOLDS.maxDiverged,
      },
    })
  } catch (err) {
    throw new UsageError(err instanceof Error ? err.message : String(err))
  }
  console.log(values.json ? JSON.stringify(report, null, 1) : formatReport(report, a, b))
  return { same: 0, different: 1, inconclusive: 2 }[report.verdict]
}

function probesCommand(argv: string[]): number {
  const { values } = parseArgs({ args: argv, options: { json: { type: 'boolean', default: false } } })
  if (values.json) {
    console.log(JSON.stringify(BUILTIN_PROBES, null, 1))
    return 0
  }
  console.log(`${BUILTIN_PROBES.id} (hash ${probeSetHash(BUILTIN_PROBES)}): ${BUILTIN_PROBES.logprobs.length} logprob prompts, ${BUILTIN_PROBES.sampling.length} sampling prompts`)
  for (const [name, prompts] of [['logprobs', BUILTIN_PROBES.logprobs], ['sampling', BUILTIN_PROBES.sampling]] as const) {
    console.log(`\n${name}:`)
    prompts.forEach((messages, i) => console.log(`  ${i + 1}. ${messages.at(-1)!.content}`))
  }
  return 0
}

async function updateCommand(argv: string[]): Promise<number> {
  const { values } = parseArgs({
    args: argv,
    options: {
      check: { type: 'boolean', default: false },
      version: { type: 'string' },
      force: { type: 'boolean', default: false },
      json: { type: 'boolean', default: false },
    },
  })
  const env = defaultEnv()
  const plan = await planUpdate(env, VERSION, { version: values.version, force: values.force })
  const say = (report: Record<string, unknown>, text: string) => console.log(values.json ? JSON.stringify(report, null, 1) : text)

  if (plan.mode === 'source') {
    if (values.version) throw new UsageError('--version applies to release binaries; in a source checkout use git checkout <tag>')
    if (values.check) {
      const git = (...args: string[]) => spawnSync('git', ['-C', plan.path, ...args], { encoding: 'utf8' })
      const fetched = git('fetch', '--quiet')
      const behind = git('rev-list', '--count', 'HEAD..@{u}')
      if (fetched.status !== 0 || behind.status !== 0) throw new Error(`cannot check ${plan.path} against its upstream: ${(fetched.stderr || behind.stderr).trim()}`)
      const commits = Number.parseInt(behind.stdout.trim(), 10) || 0
      say({ mode: 'source', path: plan.path, version: VERSION, commitsBehind: commits, updateAvailable: commits > 0 },
        commits > 0 ? `vmx ${VERSION} (source checkout at ${plan.path}) is ${commits} commit(s) behind; run vmx update` : `vmx ${VERSION} (source checkout at ${plan.path}) is up to date`)
      return commits > 0 ? 1 : 0
    }
    await updateSource(plan.path, line => console.error(line))
    say({ mode: 'source', path: plan.path, updated: true }, `Updated the source checkout at ${plan.path}`)
    return 0
  }

  if (values.check) {
    say({ mode: 'binary', current: VERSION, latest: plan.target, updateAvailable: plan.needed, path: plan.path },
      plan.needed ? `vmx ${VERSION} -> ${plan.target} is available; run vmx update` : `vmx ${VERSION} is up to date (latest release ${plan.target})`)
    return plan.needed ? 1 : 0
  }
  if (!plan.needed) {
    say({ mode: 'binary', current: VERSION, latest: plan.target, updated: false, path: plan.path }, `vmx ${VERSION} is up to date (latest release ${plan.target}); --force reinstalls`)
    return 0
  }
  console.error(`Downloading ${plan.assetUrl}`)
  await installBinary(env, plan)
  const check = spawnSync(plan.path, ['--version'], { encoding: 'utf8' })
  const installed = check.status === 0 ? check.stdout.trim() : 'unknown (the new binary did not run)'
  say({ mode: 'binary', previous: VERSION, version: installed, target: plan.target, path: plan.path, updated: true },
    `Updated vmx ${VERSION} -> ${installed} at ${plan.path} (SHA-256 verified)`)
  return check.status === 0 ? 0 : 3
}

async function main(): Promise<number> {
  const [command, ...rest] = process.argv.slice(2)
  if (process.platform === 'win32') await cleanupOld(process.execPath)
  try {
    if (command === 'snapshot') return await snapshotCommand(rest)
    if (command === 'compare') return await compareCommand(rest)
    if (command === 'probes') return probesCommand(rest)
    if (command === 'update') return await updateCommand(rest)
    if (command === '--version' || command === 'version') {
      console.log(VERSION)
      return 0
    }
    console.log(USAGE)
    return command === undefined || command === 'help' || command === '--help' ? 0 : 3
  } catch (err) {
    console.error(`vmx: ${err instanceof Error ? err.message : String(err)}`)
    return 3
  }
}

process.exitCode = await main()
