param(
  [string]$HipRoot = "C:\PROGRA~1\AMD\ROCm\7.2",
  [int]$Repeats = 100,
  [int]$Trials = 9,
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

$buildDir = Join-Path $env:TEMP "freetoken-hadamard-bench"
New-Item -ItemType Directory -Path $buildDir -Force | Out-Null
$exe = Join-Path $buildDir "bench_hadamard_qrotate.exe"
Set-Location $env:TEMP
& $compiler -O3 -std=c++17 "--offload-arch=$HipArch" `
  (Join-Path $PSScriptRoot "bench_hadamard_qrotate.hip") `
  "-L$(Join-Path $HipRoot 'lib')" -lrocblas -o $exe
if ($LASTEXITCODE -ne 0) {
  throw "HIP compilation failed with exit code $LASTEXITCODE"
}

& $exe $Repeats $Trials
if ($LASTEXITCODE -ne 0) {
  throw "Benchmark failed with exit code $LASTEXITCODE"
}
