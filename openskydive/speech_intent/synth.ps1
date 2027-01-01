# Windows Runtime, local voices only. There is no playback or recording object here.
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version 3
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$factory = [Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$streamType = [Windows.Media.SpeechSynthesis.SpeechSynthesisStream,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime]
$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { $_.Name -eq "AsTask" -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation' + [char]96 + '1' -and $_.GetGenericArguments().Count -eq 1 } | Select-Object -First 1
if (!$asTask) { throw "No projected method" }
$asTask = $asTask.MakeGenericMethod($streamType)
$raw = [Console]::OpenStandardInput()
$reader = [IO.StreamReader]::new($raw, [Text.Encoding]::UTF8)
try { $requests = $reader.ReadToEnd() | ConvertFrom-Json }
finally { $reader.Dispose() }
$target = [Console]::OpenStandardOutput()
$writer = [IO.BinaryWriter]::new($target)
try {
    foreach ($v in $requests) {
        if ($v.voice -cnotin @('Huihui','Yaoyao','Kangkang') -or !$v.text -or $v.text.Length -gt 512) { throw 'Invalid local test fixture' }
        $voice = $factory::AllVoices | Where-Object { $_.Language -eq 'zh-CN' -and $_.DisplayName -eq ('Microsoft ' + $v.voice) } | Select-Object -First 1
        if (!$voice) { throw 'Missing local voice' }
        $synth = $factory::new()
        try {
            $synth.Voice = $voice
            $synth.Options.SpeakingRate = 1.0
            $async = $synth.SynthesizeTextToStreamAsync($v.text)
            $task = $asTask.Invoke($null,@($async))
            if (!$task.Wait(15000)) { throw 'Synthesis timeout' }
            $stream = $task.Result
            try {
                $source = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream)
                $mem = [IO.MemoryStream]::new()
                try {
                    $source.CopyTo($mem)
                    $bytes = $mem.GetBuffer()
                    try {
                        $writer.Write([int]$mem.Length)
                        $writer.Write($bytes,0,[int]$mem.Length)
                        $writer.Flush()
                    } finally { [Array]::Clear($bytes,0,$bytes.Length) }
                } finally { $mem.Dispose(); $source.Dispose() }
            } finally { $stream.Dispose() }
        } finally { $synth.Dispose() }
    }
} finally { $writer.Dispose() }
