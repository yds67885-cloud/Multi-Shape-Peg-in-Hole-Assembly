param(
    [Parameter(Mandatory=$true)][double[]]$ReviewedStartM,
    [int[]]$Trials=@(1,2,3,4,5,6,7),
    [ValidateSet("0.2","0.3")][double]$FbtaStepDeg=.2,
    [switch]$FastSearch,
    [switch]$NearMouthProfileAlignment,
    [switch]$SurfaceXProbe,
    [double]$VerifyInitialRzDeg=0,
    [switch]$InitialClearanceLift,
    [string]$VisionScene,
    [string]$ResultDirectory
)
$ErrorActionPreference='Stop'
$root=(Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
Set-Location $root
$out='outputs/franka_wave_trial_20261209'
. (Join-Path $PSScriptRoot "release_environment.ps1")
$xyz=$ReviewedStartM
if ($VisionScene) {
    $VisionScene = (Resolve-Path -LiteralPath $VisionScene).Path
    foreach ($file in 'hole_mask.png','hole_mask_metadata.json') {
        if (-not (Test-Path -LiteralPath (Join-Path $VisionScene $file) -PathType Leaf)) {
            throw "Vision scene is missing $file"
        }
    }
}
if($InitialClearanceLift -and ($xyz.Count -ne 3 -or $xyz[2] -lt .052 -or $xyz[2] -ge .054)){
    throw 'Reviewed initial clearance lift requires a measured Z in [52,54) mm'
}
if($FastSearch -and $FbtaStepDeg -ne .3){throw 'Fast search comparison uses the successful 0.3-degree insertion setting'}
if($NearMouthProfileAlignment -and !$FastSearch){throw 'Near-mouth profile alignment requires fast search'}
if($SurfaceXProbe -and !$NearMouthProfileAlignment){throw 'Surface X probe requires near-mouth profile alignment'}
if($VerifyInitialRzDeg -ne 0 -and (!$SurfaceXProbe -or $Trials.Count -ne 1 -or $Trials[0] -ne 7 -or [math]::Abs($VerifyInitialRzDeg) -lt 1 -or [math]::Abs($VerifyInitialRzDeg) -gt 10)){
    throw 'Initial Rz verification requires point 7, surface probing and an offset of 1 to 10 degrees'
}
if ($ResultDirectory) {
    $ResultDirectory = (Resolve-Path -LiteralPath $ResultDirectory).Path
}
$kind=if($FastSearch){'tilt03fast'}elseif($FbtaStepDeg -eq .3){'tilt03'}else{'tilt02'}
foreach($trial in $Trials) {
    if ($trial -lt 1 -or $trial -gt 8) {throw "Unexpected repeat group"}
    $id='{0:D2}'-f $trial
    if ($ResultDirectory) {
        $previous = @(Get-ChildItem -LiteralPath $ResultDirectory -Directory -Filter '??_点位??')
        if ($previous.Name -match "_点位$id$") { throw "Point $id has a complete record already" }
        $recordNumber = if ($SurfaceXProbe) { $trial } else { $previous.Count + 1 }
        $trialDirectory = Join-Path $ResultDirectory ('{0:D2}_点位{1}' -f $recordNumber,$id)
    }
    $stem="$out/${kind}_3_3_${id}_position_$(Get-Date -Format 'yyyyMMdd_HHmmss')"
    $xyzText=($xyz|ForEach-Object {$_.ToString([Globalization.CultureInfo]::InvariantCulture)}) -join ' '
    Write-Output "POSITIONING tilt $trial from $xyzText"
    $liftArg=if($InitialClearanceLift){' --reviewed-clearance-lift'}else{''}
    $rzArg=if($VerifyInitialRzDeg -ne 0){' --initial-local-rz-deg '+$VerifyInitialRzDeg.ToString([Globalization.CultureInfo]::InvariantCulture)}else{''}
    $cmd="$remoteEnv cd ~/dian/franka_trial_wave_20261209; ~/anaconda3/envs/test/bin/python -u position_wave_tilt_3_3_reset.py $trial $xyzText --repeat-auto --from-calibration$liftArg$rzArg"
    $InitialClearanceLift=$false
    $pos=Start-Process ssh -WindowStyle Hidden -PassThru -ArgumentList "$sshBase `"$cmd`"" -RedirectStandardOutput "$stem.log" -RedirectStandardError "$stem.err"
    for($i=0;$i -lt 40;$i++){
        if($pos.HasExited){Get-Content "$stem.err";throw 'Positioning exited early'}
        if(Select-String -Quiet -Path "$stem.log" -SimpleMatch 'Waiting for SRI'){break}
        Start-Sleep -Milliseconds 400
    }
    if($i -eq 40){throw 'Positioning listener not ready'}
    $forceCmd="cd ~/dian/franka_trial_wave_20261209; exec ~/anaconda3/envs/test/bin/python -u sri_sensor_bridge.py $robotHost --sensor $sensorHost --seconds 240"
    $force=Start-Process ssh -WindowStyle Hidden -PassThru -ArgumentList "$sshBase `"$forceCmd`"" -RedirectStandardOutput "$stem-force.log" -RedirectStandardError "$stem-force.err"
    $pos.WaitForExit()
    if(-not $force.WaitForExit(8000)){throw 'Positioning sensor bridge still active'}
    Get-Content "$stem.log"
    if($pos.ExitCode -ne 0){Get-Content "$stem.err";throw 'Positioning failed'}
    if($VerifyInitialRzDeg -ne 0 -and !(Select-String -Quiet -Path "$stem.log" -Pattern '^MEASURED_INITIAL_LOCAL_RZ_DEG ')){
        throw 'Point 7 initial Rz was not measured'
    }
    $hover=@(Get-Content "$stem.log"|Where-Object {$_ -match '^HOVER '})
    if($hover.Count -ne 1){throw 'No verified hover'}
    $h=@($hover[0].Substring(6).Split(' ')|ForEach-Object {[double]::Parse($_,[Globalization.CultureInfo]::InvariantCulture)})
    $result=@(& "$out/run_wave_tilt_trial_force_aware.ps1" -HoverMm $h -Trial $trial -RecordPreview -RunKind $kind -FbtaStepDeg $FbtaStepDeg -FastSearch:$FastSearch -NearMouthProfileAlignment:$NearMouthProfileAlignment -SurfaceXProbe:$SurfaceXProbe -VerifyLiftedFineScan:($VerifyInitialRzDeg -ne 0) -VisionScene $VisionScene)
    $result|Write-Output
    $done=@($result|Where-Object {$_ -match '^Trial complete: '})
    if($done.Count -ne 1){throw 'Repeat did not complete'}
    $path=$done[0].Substring(16)
    if(!$ResultDirectory -and $FbtaStepDeg -eq .2){
        & $py "$out/collect_tilt_0p2_groups.py" $trial $path
        if($LASTEXITCODE){throw 'Data collection failed'}
        $dest='results/tilt02'
        $prefix=$path -replace '\.csv$',''
        Copy-Item "$prefix-search-timing.csv" (Join-Path $dest ('trial_{0:D2}_search_timing.csv'-f $trial))
    } elseif(!$ResultDirectory) {
        # Never include 0.3-degree data in the 0.2-degree result table.
        $dest=if($FastSearch){'results/tilt03fast'}else{'results/tilt03'}
        New-Item -ItemType Directory -Path $dest -Force | Out-Null
        $prefix=$path -replace '\.csv$',''
        Copy-Item $path,"$prefix-control.log","$prefix-visualization.mp4","$prefix-search-timing.csv" $dest
    }
    Write-Output "TILT_ARTIFACT $path"
    $log=$path -replace '\.csv$','-control.log'
    $line=@(Get-Content $log|Where-Object {$_ -match '^WITHDRAWN '})
    if($line.Count -ne 1){throw 'No measured clearance'}
    $expected=@($line[0].Substring(10).Split(' ')|ForEach-Object {[double]::Parse($_,[Globalization.CultureInfo]::InvariantCulture)/1000})
    $state= & ssh -o BatchMode=yes $remoteTarget 'source /opt/ros/noetic/setup.bash; source ~/franka-interface/catkin_ws/devel/setup.bash; timeout 5 rostopic echo -n 1 /franka_interface_status_publisher_node_1/franka_interface_status; timeout 5 rostopic echo -n 1 /robot_state_publisher_node_1/robot_state/O_T_EE; timeout 5 rostopic echo -n 1 /robot_state_publisher_node_1/robot_state/robot_mode'
    $state|Write-Output
    if($LASTEXITCODE -ne 0 -or -not ($state -match 'is_ready: True') -or -not ($state -match 'is_fresh: True') -or -not ($state -match '^1$')){throw 'Not ready after withdrawal'}
    $poseLine=@($state|Where-Object {$_ -match '^\['})
    if($poseLine.Count -ne 1){throw 'No fresh pose'}
    $pose=$poseLine[0]|ConvertFrom-Json
    if($pose.Count -ne 16){throw 'Invalid state'}
    $xyz=@([double]$pose[12],[double]$pose[13],[double]$pose[14])
    $err=[math]::Sqrt([math]::Pow($xyz[0]-$expected[0],2)+[math]::Pow($xyz[1]-$expected[1],2)+[math]::Pow($xyz[2]-$expected[2],2))
    if($err -gt .002 -or $xyz[2] -lt .054){throw 'Withdrawal pose not verified'}
    if ($ResultDirectory) {
        $prefix = $path -replace '\.csv$',''
        if($VerifyInitialRzDeg -ne 0 -and !(Select-String -Quiet -Path $log -Pattern '^Lifted fine scan selected measured ')){
            throw 'Point 7 completed without a verified fine scan'
        }
        New-Item -ItemType Directory -Path $trialDirectory | Out-Null
        Copy-Item -LiteralPath $path,"$prefix-control.log","$prefix-visualization.mp4","$prefix-search-timing.csv" -Destination $trialDirectory
        if($VerifyInitialRzDeg -ne 0){
            Copy-Item -LiteralPath "$stem.log" -Destination (Join-Path $trialDirectory 'initial-position.log')
        }
    }
    Write-Output "REPEAT $trial COMPLETE; next safe pose $xyz"
}
