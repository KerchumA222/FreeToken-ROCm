param(
  [string]$HipRoot = 'C:\PROGRA~1\AMD\ROCm\7.2',
  [string]$Rows = '1,4,32',
  [int]$Repeats = 1000,
  [int]$Trials = 9,
  [ValidateSet('gfx1100')]
  [string]$HipArch = 'gfx1100'
)

$ErrorActionPreference = 'Stop'
$compiler = Join-Path $HipRoot 'bin\hipcc.exe'
if (-not (Test-Path $compiler)) { throw "HIP compiler not found: $compiler" }
$env:HIP_PATH = $HipRoot
$env:ROCM_PATH = $HipRoot
$env:HIP_CLANG_PATH = Join-Path $HipRoot 'bin'
$env:PATH = "$env:HIP_CLANG_PATH;$env:PATH"
$buildDir = Join-Path $env:TEMP 'freetoken-hipbench'
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
$exe = Join-Path $buildDir 'bench_gemma_rmsnorm_q8.exe'
Set-Location $env:TEMP
& $compiler -O3 -std=c++17 "--offload-arch=$HipArch" `
  (Join-Path $PSScriptRoot 'bench_gemma_rmsnorm_q8.hip') -o $exe
if ($LASTEXITCODE -ne 0) { throw "HIP compilation failed with exit code $LASTEXITCODE" }
foreach ($rowCount in ($Rows -split ',' | ForEach-Object { [int]$_.Trim() })) {
  & $exe $rowCount $Repeats $Trials
  if ($LASTEXITCODE -ne 0) { throw "Benchmark failed for rows=$rowCount with exit code $LASTEXITCODE" }
}
