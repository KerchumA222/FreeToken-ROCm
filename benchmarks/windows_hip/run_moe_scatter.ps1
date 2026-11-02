param(
  [int]$Experts = 8,
  [int]$Hidden = 2560,
  [int]$Cols = 128,
  [int]$Tokens = 2048,
  [int]$Repeats = 200,
  [string]$HipRoot = 'C:\PROGRA~1\AMD\ROCm\7.2',
  [string]$HipArch = 'gfx1100'
)

$compiler = Join-Path $HipRoot 'bin\hipcc.exe'
if (-not (Test-Path $compiler)) { throw "HIP compiler not found: $compiler" }
$env:HIP_PATH = $HipRoot
$env:ROCM_PATH = $HipRoot
$env:HIP_CLANG_PATH = Join-Path $HipRoot 'bin'
$env:PATH = "$env:HIP_CLANG_PATH;$env:PATH"
$buildDir = Join-Path $env:TEMP 'freetoken-windows-hip'
New-Item -ItemType Directory -Force -Path $buildDir | Out-Null
$exe = Join-Path $buildDir 'bench_moe_scatter.exe'
Set-Location $env:TEMP
& $compiler -O3 -std=c++17 "--offload-arch=$HipArch" `
  (Join-Path $PSScriptRoot 'bench_moe_scatter.hip') -o $exe
if ($LASTEXITCODE -ne 0) { throw "HIP compilation failed with exit code $LASTEXITCODE" }
& $exe $Experts $Hidden $Cols $Tokens $Repeats
if ($LASTEXITCODE -ne 0) { throw "Benchmark failed with exit code $LASTEXITCODE" }
