param(
  [string]$HipRoot = "C:\PROGRA~1\AMD\ROCm\7.2",
  [int]$Hidden = 2560,
  [int]$Intermediate = 640,
  [int]$TopK = 10,
  [int]$Repeats = 200,
  [int]$Trials = 9,
  [int]$StartupDelayMs = 0,
  [uint32]$Seed = 1179929430,
  [ValidateSet(1, 2, 4, 8, 16)]
  [int]$MmvY = 1,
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
$exe = Join-Path $buildDir "bench_iq3_moe.exe"
Set-Location $env:TEMP
& $compiler -O3 -std=c++17 "--offload-arch=$HipArch" `
  "-DFT_BENCH_MMV_Y=$MmvY" `
  (Join-Path $PSScriptRoot "bench_iq3_moe.hip") -o $exe
if ($LASTEXITCODE -ne 0) {
  throw "HIP compilation failed with exit code $LASTEXITCODE"
}

& $exe $Hidden $Intermediate $TopK $Repeats $Trials $StartupDelayMs $Seed
if ($LASTEXITCODE -ne 0) {
  throw "Benchmark failed with exit code $LASTEXITCODE"
}
