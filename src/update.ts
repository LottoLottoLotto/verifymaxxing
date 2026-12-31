/**
 * `vmx update`: replace a standalone vmx binary with a newer GitHub release (SHA-256 verified), or bring a
 * source checkout up to date (git pull, npm ci, npm run build).
 */
import { createHash } from 'node:crypto'
import { spawnSync } from 'node:child_process'
import { chmod, mkdir, rename, rm, stat, writeFile } from 'node:fs/promises'
import { existsSync } from 'node:fs'
import { basename, dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'

export const RELEASE_REPO = 'LottoLottoLotto/verifymaxxing'
const API_BASE = 'https://api.github.com'
const DOWNLOAD_BASE = 'https://github.com'
/** A binary larger than this is not a vmx release (they are about 140 to 165 MB). */
const MAX_BINARY_BYTES = 256 << 20

export interface UpdateEnv {
  platform: NodeJS.Platform
  arch: string
  /** The running program: the vmx binary itself, or node/bun running a script. */
  execPath: string
  /** The entry script, for a source checkout (unused for a standalone binary). */
  scriptPath: string
  fetchImpl: typeof fetch
  /** Sent as a bearer token to the GitHub API when set (higher rate limit). */
  githubToken?: string
}

export function defaultEnv(): UpdateEnv {
  return {
    platform: process.platform,
    arch: process.arch,
    execPath: process.env.VMX_UPDATE_TARGET ?? process.execPath,
    scriptPath: fileURLToPath(import.meta.url),
    fetchImpl: fetch,
    githubToken: process.env.GITHUB_TOKEN || process.env.GH_TOKEN || undefined,
  }
}

/** Whether vmx runs as a standalone binary (as opposed to node or bun running the scripts). */
export function isStandalone(execPath: string): boolean {
  const name = execPath.split(/[\\/]/).at(-1) ?? ''
  return !/^(node|nodejs|bun|deno)(\.exe)?$/i.test(name)
}

/** The release asset for a platform, e.g. `vmx-linux-x64`, `vmx-windows-x64.exe`. */
export function assetName(platform: NodeJS.Platform, arch: string): string {
  const os = { linux: 'linux', darwin: 'darwin', win32: 'windows' }[platform as string]
  if (!os || (arch !== 'x64' && arch !== 'arm64') || (os === 'windows' && arch !== 'x64')) {
    throw new Error(`no vmx release binary is published for ${platform}/${arch}; install from source instead`)
  }
  return `vmx-${os}-${arch}${os === 'windows' ? '.exe' : ''}`
}

/** -1, 0 or 1 as version a is older than, equal to or newer than b ("v0.2.0", "0.10.1", "1.0.0-rc.1"). */
export function compareVersions(a: string, b: string): number {
  const parse = (v: string) => {
    const [core = '', pre] = v.trim().replace(/^v/, '').split('-', 2)
    return { nums: core.split('.').map(n => Number.parseInt(n, 10) || 0), pre }
  }
  const x = parse(a)
  const y = parse(b)
  for (let i = 0; i < Math.max(x.nums.length, y.nums.length); i++) {
    const d = (x.nums[i] ?? 0) - (y.nums[i] ?? 0)
    if (d !== 0) return d < 0 ? -1 : 1
  }
  if (x.pre === y.pre) return 0
  if (x.pre === undefined) return 1 // a release is newer than its pre-release
  if (y.pre === undefined) return -1
  return x.pre < y.pre ? -1 : 1
}

/** The hex SHA-256 that a `sha256sum`-style checksums file lists for `name`. */
export function checksumFor(checksums: string, name: string): string {
  for (const line of checksums.split('\n')) {
    const m = line.trim().match(/^([0-9a-fA-F]{64})\s+\*?(.+)$/)
    if (m && m[2]!.trim() === name) return m[1]!.toLowerCase()
  }
  throw new Error(`checksums.txt lists no ${name}`)
}

async function get(env: UpdateEnv, url: string, accept: string, limit: number): Promise<Buffer> {
  const headers: Record<string, string> = { accept, 'user-agent': 'vmx-update' }
  if (env.githubToken && url.startsWith(API_BASE)) headers.authorization = `Bearer ${env.githubToken}`
  const res = await env.fetchImpl(url, { headers, redirect: 'follow' })
  if (!res.ok) throw new Error(`GET ${url}: HTTP ${res.status}`)
  const body = Buffer.from(await res.arrayBuffer())
  if (body.length > limit) throw new Error(`GET ${url}: ${body.length} bytes is more than expected`)
  return body
}

/** The tag of the latest release (not a draft or pre-release). */
export async function latestTag(env: UpdateEnv): Promise<string> {
  let body: Buffer
  try {
    body = await get(env, `${API_BASE}/repos/${RELEASE_REPO}/releases/latest`, 'application/vnd.github+json', 1 << 20)
  } catch (err) {
    if (err instanceof Error && / HTTP 404$/.test(err.message)) throw new Error(`${RELEASE_REPO} has no published release yet`)
    throw err
  }
  const tag = (JSON.parse(body.toString('utf8')) as { tag_name?: unknown }).tag_name
  if (typeof tag !== 'string' || tag.trim() === '') throw new Error('the latest GitHub release has no tag')
  return tag.trim()
}

export interface UpdatePlan {
  mode: 'binary' | 'source'
  current: string
  target: string
  /** The target is newer than the running version (or --force / --version asks for it anyway). */
  needed: boolean
  /** Binary: the file that is replaced. Source: the checkout that is updated. */
  path: string
  asset?: string
  assetUrl?: string
  checksumsUrl?: string
}

export async function planUpdate(env: UpdateEnv, current: string, options: { version?: string; force?: boolean } = {}): Promise<UpdatePlan> {
  if (!isStandalone(env.execPath)) {
    const root = resolve(dirname(env.scriptPath), '..', '..')
    return { mode: 'source', current, target: 'latest commit', needed: true, path: root }
  }
  const target = options.version ? (options.version.startsWith('v') ? options.version : `v${options.version}`) : await latestTag(env)
  const asset = assetName(env.platform, env.arch)
  const base = `${DOWNLOAD_BASE}/${RELEASE_REPO}/releases/download/${target}`
  const needed = Boolean(options.force || options.version) || compareVersions(target, current) > 0
  return { mode: 'binary', current, target, needed, path: env.execPath, asset, assetUrl: `${base}/${asset}`, checksumsUrl: `${base}/checksums.txt` }
}

/**
 * Download the plan's binary, check its SHA-256 against the release's checksums.txt, and put it in place
 * of the running one. Nothing is written next to the target until the checksum matches.
 */
export async function installBinary(env: UpdateEnv, plan: UpdatePlan): Promise<void> {
  if (plan.mode !== 'binary' || !plan.asset || !plan.assetUrl || !plan.checksumsUrl) throw new Error('not a binary update')
  const checksums = (await get(env, plan.checksumsUrl, 'text/plain', 1 << 20)).toString('utf8')
  const want = checksumFor(checksums, plan.asset)
  const binary = await get(env, plan.assetUrl, 'application/octet-stream', MAX_BINARY_BYTES)
  const got = createHash('sha256').update(binary).digest('hex')
  if (got !== want) throw new Error(`SHA-256 mismatch for ${plan.asset}: checksums.txt says ${want}, the download is ${got}; nothing was replaced`)

  const target = plan.path
  const dir = dirname(target)
  await mkdir(dir, { recursive: true })
  const tmp = join(dir, `.${basename(target)}.update-${process.pid}`)
  await writeFile(tmp, binary, { mode: 0o755 })
  try {
    await chmod(tmp, 0o755)
    if (env.platform === 'win32') {
      // Windows lets a running executable be renamed, not overwritten: move it aside first.
      const old = `${target}.old`
      await rm(old, { force: true })
      if (existsSync(target)) await rename(target, old)
      await rename(tmp, target)
    } else {
      await rename(tmp, target) // atomic; the running process keeps its open copy
    }
  } catch (err) {
    await rm(tmp, { force: true })
    throw err
  }
}

/** The commands that bring a source checkout up to date. */
export function sourceSteps(root: string): { cmd: string; args: string[] }[] {
  const npm = process.platform === 'win32' ? 'npm.cmd' : 'npm'
  return [
    { cmd: 'git', args: ['-C', root, 'pull', '--ff-only'] },
    { cmd: npm, args: ['--prefix', root, 'ci'] },
    { cmd: npm, args: ['--prefix', root, 'run', 'build'] },
  ]
}

export async function updateSource(root: string, log: (line: string) => void): Promise<void> {
  if (!existsSync(join(root, '.git'))) {
    throw new Error(`${root} is not a git checkout; reinstall with the install script or from a release binary`)
  }
  for (const step of sourceSteps(root)) {
    log(`$ ${step.cmd} ${step.args.join(' ')}`)
    const r = spawnSync(step.cmd, step.args, { stdio: 'inherit' })
    if (r.status !== 0) throw new Error(`${step.cmd} ${step.args.join(' ')} failed (exit ${r.status ?? r.signal})`)
  }
}

/** Removes a `<binary>.old` left behind by an update on Windows (best effort). */
export async function cleanupOld(execPath: string): Promise<void> {
  const old = `${execPath}.old`
  try {
    if ((await stat(old)).isFile()) await rm(old, { force: true })
  } catch {
    // nothing left behind, or still in use
  }
}
