# make_video.py が書き出したコマ（PNG と frames.json）を、Windows の動画機能（MediaComposition）で MP4 にする
# 使い方: powershell -File make_video.ps1 -Frames results\videos\ship_frames -Out results\videos\ship.mp4 [-Bitrate 1000000]
param([Parameter(Mandatory)][string]$Frames, [Parameter(Mandatory)][string]$Out, [int]$Bitrate = 1500000)
$ErrorActionPreference = 'Stop'
$Frames = (Resolve-Path $Frames).Path
$Out = [IO.Path]::GetFullPath((Join-Path (Get-Location) $Out))
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$ext = [System.WindowsRuntimeSystemExtensions].GetMethods()
$asOp = ($ext | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]
$asProg = ($ext | Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperationWithProgress`2' })[0]
function Wait-Op($op, [type]$t) { $task = $asOp.MakeGenericMethod($t).Invoke($null, @($op)); $task.Wait(); $task.Result }
[void][Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]
[void][Windows.Storage.StorageFolder, Windows.Storage, ContentType = WindowsRuntime]
[void][Windows.Media.Editing.MediaComposition, Windows.Media.Editing, ContentType = WindowsRuntime]
[void][Windows.Media.MediaProperties.MediaEncodingProfile, Windows.Media.MediaProperties, ContentType = WindowsRuntime]
[void][Windows.Media.Transcoding.TranscodeFailureReason, Windows.Media.Transcoding, ContentType = WindowsRuntime]

$list = Get-Content (Join-Path $Frames 'frames.json') -Raw -Encoding utf8 | ConvertFrom-Json
$comp = New-Object Windows.Media.Editing.MediaComposition
$add = [System.Collections.Generic.ICollection[Windows.Media.Editing.MediaClip]].GetMethod('Add')
foreach ($f in $list) {
    $file = Wait-Op ([Windows.Storage.StorageFile]::GetFileFromPathAsync((Join-Path $Frames $f.file))) ([Windows.Storage.StorageFile])
    $clip = Wait-Op ([Windows.Media.Editing.MediaClip]::CreateFromImageFileAsync($file, [TimeSpan]::FromSeconds([double]$f.dur))) ([Windows.Media.Editing.MediaClip])
    [void]$add.Invoke($comp.Clips, @($clip))
}
"clips $($list.Count)  duration $($comp.Duration)"
$dir = Wait-Op ([Windows.Storage.StorageFolder]::GetFolderFromPathAsync([IO.Path]::GetDirectoryName($Out))) ([Windows.Storage.StorageFolder])
$outFile = Wait-Op ($dir.CreateFileAsync([IO.Path]::GetFileName($Out), [Windows.Storage.CreationCollisionOption]::ReplaceExisting)) ([Windows.Storage.StorageFile])
$prof = [Windows.Media.MediaProperties.MediaEncodingProfile]::CreateMp4([Windows.Media.MediaProperties.VideoEncodingQuality]::HD1080p)
$prof.Audio = $null
$prof.Video.Bitrate = $Bitrate
$prof.Video.FrameRate.Numerator = 30; $prof.Video.FrameRate.Denominator = 1
$op = $comp.RenderToFileAsync($outFile, [Windows.Media.Editing.MediaTrimmingPreference]::Precise, $prof)
$task = $asProg.MakeGenericMethod([Windows.Media.Transcoding.TranscodeFailureReason], [double]).Invoke($null, @($op))
$task.Wait()
"result $($task.Result)  size $((Get-Item $Out).Length)"

