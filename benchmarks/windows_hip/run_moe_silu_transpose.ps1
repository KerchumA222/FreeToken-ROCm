param(
  [string]$HipRoot = "C:\PROGRA~1\AMD\ROCm\7.2",
  [int]$Experts = 8,
  [int]$Intermediate = 640,
  [int]$Cols = 512,
  [int]$Repeats = 50,
  [int]$Trials = 7,
  [ValidateSet("gfx1100", "gfx1030")]
  [string]$HipArch = "gfx1100"
)

$ErrorActionPreference = "Stop"
$compiler = Join-Path $HipRoot "bin\hipcc.exe"
if (-not (Test-Path $compiler)) {
  throw "HIP compiler not found: $compiler"
}

$env:HIP_PATH = $HipRoot
$env:ROCM_PATH = $HipRoot
$env:HIP_CLANG_PATH = Join-Path $HipRoot "bin"
$env:PATH = "$env:HIP_CLANG_PATH;$env:PATH"

$buildDir = Join-Path $env:TEMP "freetoken-hipbench"
New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
$exe = Join-Path $buildDir "bench_moe_silu_transpose.exe"
Set-Location $env:TEMP
& $compiler -O3 -std=c++17 "--offload-arch=$HipArch" `
  (Join-Path $PSScriptRoot "bench_moe_silu_transpose.hip") -o $exe
if ($LASTEXITCODE -ne 0) {
  throw "HIP compilation failed with exit code $LASTEXITCODE"
}

& $exe $Experts $Intermediate $Cols $Repeats $Trials
if ($LASTEXITCODE -ne 0) {
  throw "Benchmark failed with exit code $LASTEXITCODE"
}
