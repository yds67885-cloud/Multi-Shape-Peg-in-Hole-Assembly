$py = if ($env:PEG_PYTHON) { $env:PEG_PYTHON } else { 'python' }
$robotHost = $env:PEG_ROBOT_HOST
$visionHost = $env:PEG_VISION_HOST
$sensorHost = $env:PEG_SRI_HOST
foreach ($address in $robotHost, $visionHost, $sensorHost) {
    $parsed = $null
    if (!$address -or ![Net.IPAddress]::TryParse($address, [ref]$parsed) -or
        $parsed.AddressFamily -ne [Net.Sockets.AddressFamily]::InterNetwork -or
        $address -notmatch '^\d{1,3}(\.\d{1,3}){3}$') {
        throw 'Set PEG_ROBOT_HOST, PEG_VISION_HOST and PEG_SRI_HOST to the experiment IPv4 addresses.'
    }
}
if ($env:PEG_ROBOT_USER -cnotmatch '^[A-Za-z_][A-Za-z0-9_.-]*$') {
    throw 'Set PEG_ROBOT_USER to the control computer SSH user.'
}
$remoteTarget = "$($env:PEG_ROBOT_USER)@$robotHost"
$sshBase = "-o BatchMode=yes $remoteTarget"
$remoteEnv = 'source /opt/ros/noetic/setup.bash; source ~/franka-interface/catkin_ws/devel/setup.bash; export PYTHONPATH="$HOME/dian:${PYTHONPATH:-}";'
$remoteEnv += " export PEG_ROBOT_HOST=$robotHost PEG_VISION_HOST=$visionHost;"
