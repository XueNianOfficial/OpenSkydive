param([string]$SdkVersion = '10.0.26100.0', [switch]$StrictQpcCandidate, [switch]$StageTraceCandidate)
$ErrorActionPreference = 'Stop'
if ($StrictQpcCandidate -and $StageTraceCandidate) { throw 'Choose one distinct candidate variant' }
if ($SdkVersion -notmatch '^\d+\.\d+\.\d+\.\d+$') { throw 'Invalid SDK version' }
$repo = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
if (!(Test-Path -LiteralPath $vswhere)) { throw 'Local vswhere not found; do not install a toolchain automatically' }
$vs = (& $vswhere -latest -products '*' -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath | Select-Object -First 1)
if (!$vs) { throw 'Existing x64 MSVC BuildTools not available' }
$vcvars = Join-Path $vs 'VC\Auxiliary\Build\vcvars64.bat'
$cppwinrt = Join-Path ${env:ProgramFiles(x86)} "Windows Kits\10\Include\$SdkVersion\cppwinrt"
if (!(Test-Path -LiteralPath $vcvars) -or !(Test-Path -LiteralPath "$cppwinrt\winrt\Windows.Graphics.Capture.h")) {
    throw 'Existing Windows SDK/cppwinrt headers not available; no install fallback'
}
$out = Join-Path $repo $(if ($StageTraceCandidate) {'artifacts\duplex\wgc_owned_bridge_stage_qpc_p0'} elseif ($StrictQpcCandidate) {'artifacts\duplex\wgc_owned_bridge_strict_qpc_v1'} else {'artifacts\duplex\wgc_owned_bridge'})
if (($StrictQpcCandidate -or $StageTraceCandidate) -and (Test-Path -LiteralPath (Join-Path $out 'openskydive_wgc_owned.exe'))) { throw 'Candidate already exists; do not overwrite the pinned artifact' }
$define = $(if ($StageTraceCandidate) {' /DOPENSKYDIVE_WGC_STRICT_QPC_EMISSION=1 /DOPENSKYDIVE_WGC_STAGE_TRACE_P0=1'} elseif ($StrictQpcCandidate) {' /DOPENSKYDIVE_WGC_STRICT_QPC_EMISSION=1'} else {''})
New-Item -ItemType Directory -Path $out -Force | Out-Null
$src = Join-Path $PSScriptRoot 'wgc_owned_helper.cpp'
# New local MSVC rejects C++17 experimental coroutine headers; C++20 uses standard coroutine support.
# No /MP, no GPU. Compile only. API probe is a separate explicit step.
$line = 'call "'+$vcvars+'" '+$SdkVersion+' && cl.exe /nologo /std:c++20 /EHsc /O1 /W3 /utf-8'+$define+' /I"'+$cppwinrt+'" "'+$src+'" /Fo"'+$out+'\wgc_owned_helper.obj" /Fe"'+$out+'\openskydive_wgc_owned.exe" /link d3d11.lib dxgi.lib windowsapp.lib runtimeobject.lib dwmapi.lib user32.lib'
& cmd.exe /d /c $line
if ($LASTEXITCODE -ne 0) { throw "WGC compile failed (exit $LASTEXITCODE)" }
Get-FileHash -Algorithm SHA256 -LiteralPath (Join-Path $out 'openskydive_wgc_owned.exe')


if ($StrictQpcCandidate -or $StageTraceCandidate) {
    $policy = Join-Path $PSScriptRoot 'strict_qpc_policy_test.cpp'
    $policyLine = 'call "'+$vcvars+'" '+$SdkVersion+' && cl.exe /nologo /std:c++20 /EHsc /O1 /W3 "'+$policy+'" /Fo"'+$out+'\strict_qpc_policy_test.obj" /Fe"'+$out+'\strict_qpc_policy_test.exe"'
    & cmd.exe /d /c $policyLine
    if ($LASTEXITCODE -ne 0) { throw 'Strict pure CPU policy compile failed' }
    & (Join-Path $out 'strict_qpc_policy_test.exe')
    if ($LASTEXITCODE -ne 0) { throw 'Strict pure CPU policy test failed' }
}

if ($StageTraceCandidate) {
    $policy = Join-Path $PSScriptRoot 'stage_trace_policy_test.cpp'
    $policyLine = 'call "'+$vcvars+'" '+$SdkVersion+' && cl.exe /nologo /std:c++20 /EHsc /O1 /W3 "'+$policy+'" /Fo"'+$out+'\stage_trace_policy_test.obj" /Fe"'+$out+'\stage_trace_policy_test.exe"'
    & cmd.exe /d /c $policyLine
    if ($LASTEXITCODE -ne 0) { throw 'Stage absolute deadline pure CPU compile failed' }
    & (Join-Path $out 'stage_trace_policy_test.exe')
    if ($LASTEXITCODE -ne 0) { throw 'Stage absolute deadline pure CPU test failed' }
}
