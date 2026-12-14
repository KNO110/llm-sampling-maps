# Local launcher for a project virtual environment. Pass normal lsm arguments.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$exe = Join-Path $root '.venv/Scripts/lsm.exe'
if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
    throw 'Install llm-sampling-maps into the project .venv first.'
}
$oldPath = $env:PATH
$oldLibrary = $env:LSM_LLAMA_LIB
try {
    $lib = Join-Path $root '.local/runtime'
    if (-not $env:LSM_LLAMA_LIB -and (Test-Path -LiteralPath $lib -PathType Container)) {
        $env:LSM_LLAMA_LIB = $lib
    }
    if ($env:LSM_LLAMA_LIB) {
        $env:PATH = "$env:LSM_LLAMA_LIB;$oldPath"
    }
    & $exe @args
    $code = $LASTEXITCODE
} finally {
    $env:PATH = $oldPath
    $env:LSM_LLAMA_LIB = $oldLibrary
}
exit $code
