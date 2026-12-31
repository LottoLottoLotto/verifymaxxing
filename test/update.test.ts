import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { mkdtemp, readFile, stat, writeFile } from 'node:fs/promises'
import { tmpdir } from 'node:os'
import { join } from 'node:path'
import test from 'node:test'
import { VERSION } from '../src/snapshot.js'
import { assetName, checksumFor, compareVersions, installBinary, isStandalone, planUpdate, type UpdateEnv } from '../src/update.js'

const sha = (b: Buffer | string) => createHash('sha256').update(b).digest('hex')

/** A fake GitHub: the latest release `tag`, and release files by name. */
function github(tag: string, files: Record<string, Buffer | string>) {
  const asked: string[] = []
  const fetchImpl = (async (url: string | URL | Request) => {
    const u = String(url)
    asked.push(u)
    if (u.endsWith('/releases/latest')) return Response.json({ tag_name: tag })
    const name = u.split('/').at(-1)!
    const body = files[name]
    return body === undefined ? new Response('not found', { status: 404 }) : new Response(typeof body === 'string' ? body : new Uint8Array(body))
  }) as typeof fetch
  return { fetchImpl, asked }
}

function env(execPath: string, fetchImpl: typeof fetch, platform: NodeJS.Platform = 'linux', arch = 'x64'): UpdateEnv {
  return { platform, arch, execPath, scriptPath: '/repo/dist/src/update.js', fetchImpl }
}

test('the version in package.json is the one vmx reports', async () => {
  const pkg = JSON.parse(await readFile(new URL('../../package.json', import.meta.url), 'utf8')) as { version: string }
  assert.equal(pkg.version, VERSION)
})

test('release assets are named per platform, and unsupported ones are refused', () => {
  assert.equal(assetName('linux', 'x64'), 'vmx-linux-x64')
  assert.equal(assetName('linux', 'arm64'), 'vmx-linux-arm64')
  assert.equal(assetName('darwin', 'arm64'), 'vmx-darwin-arm64')
  assert.equal(assetName('darwin', 'x64'), 'vmx-darwin-x64')
  assert.equal(assetName('win32', 'x64'), 'vmx-windows-x64.exe')
  assert.throws(() => assetName('win32', 'arm64'), /no vmx release binary/)
  assert.throws(() => assetName('freebsd', 'x64'), /no vmx release binary/)
})

test('versions compare numerically, and a release is newer than its pre-release', () => {
  assert.equal(compareVersions('v0.2.0', '0.1.0'), 1)
  assert.equal(compareVersions('0.10.0', '0.9.9'), 1)
  assert.equal(compareVersions('v1.0.0', '1.0.0'), 0)
  assert.equal(compareVersions('1.0.0-rc.1', '1.0.0'), -1)
  assert.equal(compareVersions('0.1.0', 'v0.2.0'), -1)
})

test('only node, bun or deno running the scripts counts as a source install', () => {
  assert.equal(isStandalone('/usr/bin/node'), false)
  assert.equal(isStandalone('C:\\Program Files\\nodejs\\node.exe'), false)
  assert.equal(isStandalone('/home/u/.bun/bin/bun'), false)
  assert.equal(isStandalone('/usr/local/bin/vmx'), true)
  assert.equal(isStandalone('C:\\tools\\vmx.exe'), true)
})

test('checksums are read from sha256sum output', () => {
  const file = `${'a'.repeat(64)}  vmx-linux-x64\n${'B'.repeat(64)} *vmx-windows-x64.exe\n`
  assert.equal(checksumFor(file, 'vmx-linux-x64'), 'a'.repeat(64))
  assert.equal(checksumFor(file, 'vmx-windows-x64.exe'), 'b'.repeat(64))
  assert.throws(() => checksumFor(file, 'vmx-darwin-arm64'), /lists no vmx-darwin-arm64/)
})

test('a newer release replaces the binary after its checksum matches', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'vmx-update-'))
  const exe = join(dir, 'vmx')
  await writeFile(exe, 'old binary', { mode: 0o755 })
  const fresh = Buffer.from('#!/bin/sh\necho 9.9.9\n')
  const gh = github('v9.9.9', { 'vmx-linux-x64': fresh, 'checksums.txt': `${sha(fresh)}  vmx-linux-x64\n` })
  const e = env(exe, gh.fetchImpl)

  const plan = await planUpdate(e, '0.1.0')
  assert.equal(plan.mode, 'binary')
  assert.equal(plan.needed, true)
  assert.equal(plan.assetUrl, 'https://github.com/LottoLottoLotto/verifymaxxing/releases/download/v9.9.9/vmx-linux-x64')
  await installBinary(e, plan)
  assert.deepEqual(await readFile(exe), fresh)
  if (process.platform !== 'win32') assert.equal((await stat(exe)).mode & 0o111, 0o111, 'executable')
})

test('a download whose checksum does not match replaces nothing', async () => {
  const dir = await mkdtemp(join(tmpdir(), 'vmx-update-'))
  const exe = join(dir, 'vmx')
  await writeFile(exe, 'old binary', { mode: 0o755 })
  const gh = github('v9.9.9', { 'vmx-linux-x64': 'tampered', 'checksums.txt': `${sha('genuine')}  vmx-linux-x64\n` })
  const e = env(exe, gh.fetchImpl)
  await assert.rejects(installBinary(e, await planUpdate(e, '0.1.0')), /SHA-256 mismatch.*nothing was replaced/)
  assert.equal(await readFile(exe, 'utf8'), 'old binary')
})

test('an up-to-date binary is left alone unless forced or a version is named', async () => {
  const gh = github('v0.2.0', {})
  const e = env('/usr/local/bin/vmx', gh.fetchImpl)
  assert.equal((await planUpdate(e, '0.2.0')).needed, false)
  assert.equal((await planUpdate(e, '0.3.0')).needed, false, 'a newer local build is not downgraded')
  assert.equal((await planUpdate(e, '0.2.0', { force: true })).needed, true)
  const pinned = await planUpdate(e, '0.2.0', { version: '0.1.0' })
  assert.equal(pinned.needed, true)
  assert.equal(pinned.target, 'v0.1.0')
  assert.equal(gh.asked.filter(u => u.endsWith('/releases/latest')).length, 3, 'a named version needs no lookup')
})

test('a source checkout is updated with git and npm, not with a binary', async () => {
  const gh = github('v9.9.9', {})
  const plan = await planUpdate(env('/usr/bin/node', gh.fetchImpl), '0.1.0')
  assert.equal(plan.mode, 'source')
  assert.equal(plan.path, '/repo')
  assert.equal(gh.asked.length, 0)
})
