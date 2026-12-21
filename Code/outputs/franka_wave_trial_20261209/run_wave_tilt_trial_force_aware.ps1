param(
    [Parameter(Mandatory=$true)]
    [double[]] $HoverMm,
    [ValidateRange(1,8)] [int] $Trial = 1,
    [switch] $RecordPreview,
    [double[]] $ResumeAfterScan,
    [double[]] $ResumeViewAxis,
    [switch] $ResumeFineJam,
    [switch] $ResumeVerifiedProfile,
    [switch] $ManualWithdraw,
    [double[]] $ResumeContactZeroRaw,
    [switch] $ResumeInsertion,
    [double] $OperatorXCorrectionMm = 0,
    [ValidateSet("trial","repeat","tilt","tilt02","tilt03","tilt03fast")] [string] $RunKind = "trial",
    [ValidateSet("0.2","0.3")] [double] $FbtaStepDeg = .2,
    [switch] $FastSearch,
    [switch] $NearMouthProfileAlignment,
    [switch] $SurfaceXProbe,
    [switch] $VerifyLiftedFineScan,
    [string] $VisionScene
)
$ErrorActionPreference = 'Stop'
if ($HoverMm.Count -ne 3) { throw 'Supply the three measured hover coordinates in mm.' }
if (($FbtaStepDeg -eq .3) -ne ($RunKind -in 'tilt03','tilt03fast')) { throw 'Keep 0.3 degree runs separate from the 0.2 degree experiment.' }
if ([bool]$FastSearch -ne ($RunKind -eq 'tilt03fast')) { throw 'Keep fast-search comparison separate from baseline.' }
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $root
$out = 'outputs/franka_wave_trial_20261209'
. (Join-Path $PSScriptRoot "release_environment.ps1")
$remoteDir = 'dian/franka_trial_wave_20261209'
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$id = "{0:D2}" -f $Trial
$stem = "$out/${RunKind}_${id}_$stamp"
$remoteCsv = "${RunKind}_${id}_$stamp.csv"
$remoteLog = "${RunKind}_${id}_$stamp.log"
$camera = $null
$force = $null
$control = $null
try {
    # Same 345-native-pixel crop and 400px working image; shift toward the landing side.
    $roiX = if ($Trial -in 5,6,7) {1618} elseif ($Trial -in 1,2,3) {1704} else {1661}
    $roiY = 1656
    $reference = 'outputs/franka_kinect_calibration_reset_20261211/hole_reference_3072p.png'
    $holeMask = 'outputs/franka_kinect_calibration_reset_20261211/hole_mask.png'
    if ($VisionScene) {
        $reference = Join-Path $VisionScene 'scene_3072p.png'
        $holeMask = Join-Path $VisionScene 'hole_mask.png'
        $metadata = Get-Content (Join-Path $VisionScene 'hole_mask_metadata.json') -Raw | ConvertFrom-Json
        $offset = $metadata.work_roi_offset_px
        if ($offset.Count -ne 2) { throw 'Scene must provide the two native-pixel ROI offsets.' }
        $roiX += [int]$offset[0]
        $roiY += [int]$offset[1]
    }
    $guidanceErosion = 4
    $rawHoleGuidance = ''
    if ($FastSearch -and $NearMouthProfileAlignment) {
        $guidanceErosion = 0
        $axis = & $py -c 'import json, sys; sys.path.insert(0, sys.argv[1]); from franka_fast_search import view_image_axis; print(*view_image_axis(json.load(open(sys.argv[2], encoding="utf-8"))))' "$out/controller" 'outputs/franka_kinect_calibration_reset_20261211/calibration_result.json'
        if ($LASTEXITCODE -ne 0 -or -not $axis) { throw 'Calibrated view-axis direction is unavailable.' }
        $rawHoleGuidance = " --raw-hole-guidance --view-image-axis $axis"
    }
    $referenceArg = if (Test-Path -LiteralPath $reference -PathType Leaf) { "`"$reference`" " } else { "" }
    $cameraArgs = "-u $out/vision/franka_perception_observe.py ${referenceArg}--hole-mask `"$holeMask`" --guidance-erode-px $guidanceErosion$rawHoleGuidance --roi $roiX $roiY 345 --resolution 3072p --median-frames 3 --frames 18000 --observe-on $visionHost --preview"
    if ($RecordPreview) { $cameraArgs += " --record-preview $stem-visualization.mp4" }
    $camera = Start-Process $py -WindowStyle Hidden -PassThru -ArgumentList $cameraArgs -RedirectStandardOutput "$stem-vision.log" -RedirectStandardError "$stem-vision.err"
    for ($i = 0; $i -lt 60; $i++) {
        if ($camera.HasExited) { throw 'Camera process exited before controller connection.' }
        if (Get-NetTCPConnection -LocalPort 5005 -State Listen -ErrorAction SilentlyContinue) { break }
        Start-Sleep -Milliseconds 150
    }
    if ($i -eq 60) { throw 'Camera did not start listening.' }
    $hover = ($HoverMm | ForEach-Object { $_.ToString([Globalization.CultureInfo]::InvariantCulture) }) -join ' '
    $startArgs = "--reviewed-hover-mm $hover"
    if ($ResumeAfterScan) {
        if ($ResumeAfterScan.Count -ne 5) { throw 'Resume requires XYZ, surface Z and coarse spin angle.' }
        $resume = ($ResumeAfterScan | ForEach-Object { $_.ToString([Globalization.CultureInfo]::InvariantCulture) }) -join ' '
        $startArgs = "--resume-after-scan $resume"
        if ($ResumeFineJam) { $startArgs += " --resume-fine-jam" }
        if ($ResumeVerifiedProfile) { $startArgs += " --resume-verified-profile" }
        if ($ResumeContactZeroRaw) {
            if ($ResumeContactZeroRaw.Count -ne 6) { throw 'Need original six-channel force zero' }
            $priorZero = ($ResumeContactZeroRaw | ForEach-Object { $_.ToString([Globalization.CultureInfo]::InvariantCulture) }) -join ' '
            $startArgs += " --resume-contact-zero-raw $priorZero"
            if ($ResumeInsertion) { $startArgs += " --resume-insertion" }
        }
    }
    if ($ResumeViewAxis) {
        if ($ResumeViewAxis.Count -ne 3 -or -not $ResumeAfterScan -or -not $ResumeContactZeroRaw -or -not $ResumeVerifiedProfile) {
            throw 'View-axis resume needs center XY, next waypoint, the post-scan pose and its original airborne zero.'
        }
        $viewAxis = ($ResumeViewAxis | ForEach-Object { $_.ToString([Globalization.CultureInfo]::InvariantCulture) }) -join ' '
        $startArgs += " --resume-view-axis $viewAxis"
    }
    if ($OperatorXCorrectionMm -ne 0) { $startArgs += " --operator-x-correction-mm " + $OperatorXCorrectionMm.ToString([Globalization.CultureInfo]::InvariantCulture) }
    if ($ManualWithdraw) { $startArgs += " --hold-after-insertion" }
    $stepText = $FbtaStepDeg.ToString([Globalization.CultureInfo]::InvariantCulture)
    $fastArgs = if($FastSearch){' --fast-search'}else{''}
    if ($NearMouthProfileAlignment) { $fastArgs += ' --near-mouth-profile-alignment' }
    if ($SurfaceXProbe) { $fastArgs += ' --surface-x-probe' }
    if ($VerifyLiftedFineScan) { $fastArgs += ' --verify-lifted-fine-scan' }
    $run = "set -o pipefail; $remoteEnv cd ~/$remoteDir; ~/anaconda3/envs/test/bin/python -u franka_trial_runtime_frame_force.py config.json calibration_scene_reset_20261211/calibration_result.json --velocity-search --velocity-watchdog-s .15 --production-reactive --force-aware-near --frame-force-tracking --initial-contact-travel-mm 20 --max-cycles 1500 --fbta-motion-mode sequential --fbta-step-deg $stepText$fastArgs $startArgs --record-csv $remoteCsv --execute 2>&1 | tee $remoteLog"
    $control = Start-Process ssh -WindowStyle Hidden -PassThru -ArgumentList "$sshBase `"$run`"" -RedirectStandardOutput "$stem-control.log" -RedirectStandardError "$stem-control.err"
    Start-Sleep -Seconds 2
    $forceRun = "cd ~/$remoteDir; exec ~/anaconda3/envs/test/bin/python -u sri_sensor_bridge.py $robotHost --sensor $sensorHost --seconds 3600"
    $force = Start-Process ssh -WindowStyle Hidden -PassThru -ArgumentList "$sshBase `"$forceRun`"" -RedirectStandardOutput "$stem-force.log" -RedirectStandardError "$stem-force.err"

    Write-Output "Trial running: $stem"
    $control.WaitForExit()
    & scp -q -o BatchMode=yes "${remoteTarget}:$remoteDir/$remoteCsv" "$stem.csv"
    $csvCopyExit=$LASTEXITCODE
    $remoteTiming=$remoteCsv -replace '\.csv$','-search-timing.csv'
    & scp -q -o BatchMode=yes "${remoteTarget}:$remoteDir/$remoteTiming" "$stem-search-timing.csv"
    $timingCopyExit=$LASTEXITCODE
    $endpoint = if ($ManualWithdraw) {
        Select-String -Quiet -Path "$stem-control.log" -SimpleMatch "'manual_withdrawal': True"
    } else {
        if ($RunKind -in 'repeat','tilt','tilt02','tilt03','tilt03fast') {
            (Select-String -Quiet -Path "$stem-control.log" -SimpleMatch "'status': 'complete'") -and
            (Select-String -Quiet -Path "$stem-control.log" -SimpleMatch "'withdrawal_completed': True")
        } else {
            Select-String -Quiet -Path "$stem-control.log" -SimpleMatch "'status': 'complete'"
        }
    }
    if ($csvCopyExit -ne 0 -or $timingCopyExit -ne 0 -or ($null -ne $control.ExitCode -and $control.ExitCode -ne 0) -or -not $endpoint) {
        throw "Trial did not reach an insertion endpoint. See $stem-control.log"
    }
    if ($ManualWithdraw) {
        Write-Output "Insertion endpoint: $stem.csv"
    } else {
        Write-Output "Trial complete: $stem.csv"
    }
}
finally {
    foreach ($proc in @($camera,$force)) {
        if ($null -ne $proc -and -not $proc.HasExited) {
            $null = $proc.WaitForExit(5000)
        }
    }
}
