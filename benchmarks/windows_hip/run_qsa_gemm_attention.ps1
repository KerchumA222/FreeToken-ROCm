param(
  [string]$HipRoot = 'C:\PROGRA~1\AMD\ROCm\7.2',
  [int]$Context = 131072,
  [int]$TopK = 8192,
  [int]$Repeats = 50,
  [int]$Trials = 7,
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
$exe = Join-Path $buildDir 'bench_qsa_gemm_attention.exe'
Set-Location $env:TEMP
& $compiler -O3 -std=c++17 "--offload-arch=$HipArch" `
  (Join-Path $PSScriptRoot 'bench_qsa_gemm_attention.hip') `
  "-L$(Join-Path $HipRoot 'lib')" -lrocblas -o $exe
if ($LASTEXITCODE -ne 0) { throw "HIP compilation failed with exit code $LASTEXITCODE" }
& $exe $Context $TopK $Repeats $Trials
if ($LASTEXITCODE -ne 0) { throw "Benchmark failed with exit code $LASTEXITCODE" }
