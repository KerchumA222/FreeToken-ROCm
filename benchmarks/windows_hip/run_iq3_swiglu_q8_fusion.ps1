param(
  [string]$HipRoot = 'C:\PROGRA~1\AMD\ROCm\7.2',
  [int]$Repeats = 1000,
  [int]$Trials = 15,
  [ValidateSet(4, 8, 16, 32)]
  [int]$WarpsPerCta = 32,
  [ValidateSet('gfx1100', 'gfx1030')]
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
$exe = Join-Path $buildDir 'bench_iq3_swiglu_q8_fusion.exe'
Set-Location $env:TEMP
& $compiler -O3 -std=c++17 "--offload-arch=$HipArch" `
  "-DFT_FUSED_WARPS_PER_CTA=$WarpsPerCta" `
  (Join-Path $PSScriptRoot 'bench_iq3_swiglu_q8_fusion.hip') -o $exe
if ($LASTEXITCODE -ne 0) { throw "HIP compilation failed with exit code $LASTEXITCODE" }
& $exe $Repeats $Trials
if ($LASTEXITCODE -ne 0) { throw "Benchmark failed with exit code $LASTEXITCODE" }
