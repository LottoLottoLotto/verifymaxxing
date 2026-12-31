# Install the latest vmx release binary on Windows (SHA-256 verified).
#   irm https://github.com/LottoLottoLotto/verifymaxxing/releases/latest/download/install.ps1 | iex
# Environment: VMX_INSTALL_DIR (default %LOCALAPPDATA%\Programs\vmx), VMX_VERSION (a tag; default latest).
$ErrorActionPreference = 'Stop'
$repo = 'LottoLottoLotto/verifymaxxing'
$dir = if ($env:VMX_INSTALL_DIR) { $env:VMX_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'Programs\vmx' }
$asset = 'vmx-windows-x64.exe'
$base = if ($env:VMX_VERSION) { "https://github.com/$repo/releases/download/$($env:VMX_VERSION)" } else { "https://github.com/$repo/releases/latest/download" }

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("vmx-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $tmp | Out-Null
try {
  Write-Host "Downloading $base/$asset"
  Invoke-WebRequest -UseBasicParsing -Uri "$base/$asset" -OutFile (Join-Path $tmp $asset)
  Invoke-WebRequest -UseBasicParsing -Uri "$base/checksums.txt" -OutFile (Join-Path $tmp 'checksums.txt')
  $line = Get-Content (Join-Path $tmp 'checksums.txt') | Where-Object { ($_ -split '\s+')[1] -replace '^\*', '' -eq $asset } | Select-Object -First 1
  if (-not $line) { throw "checksums.txt lists no $asset" }
  $want = ($line -split '\s+')[0].ToLower()
  $got = (Get-FileHash -Algorithm SHA256 (Join-Path $tmp $asset)).Hash.ToLower()
  if ($want -ne $got) { throw "SHA-256 mismatch for $asset (expected $want, got $got); nothing was installed" }
  New-Item -ItemType Directory -Force -Path $dir | Out-Null
  Move-Item -Force (Join-Path $tmp $asset) (Join-Path $dir 'vmx.exe')
  Write-Host "Installed $(& (Join-Path $dir 'vmx.exe') --version) to $dir\vmx.exe"
  if (-not (($env:Path -split ';') -contains $dir)) { Write-Host "Add $dir to your PATH to run vmx from anywhere." }
  Write-Host 'Later: vmx update'
} finally {
  Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
}
