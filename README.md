# A Dual-Channel Visual–Force Framework for Multi-Shape Peg-in-Hole Assembly

- [Location and force data](Location%26force%20data/) contains the six supplied experiment CSV files.
- [Process video](Process%20video/Wave%20hole.mp4) shows the wave-shaped peg experiment.
- [Code](Code/) contains the vision, force acquisition, control, and logging code used for the final Franka wave-shaped experiment, plus offline checks and its robot-side velocity update.

The CSV files and video are the supplied release files. The wave-shaped video shows point 7, the run with a deliberately offset initial local Rz and a lifted fine-rotation scan. The code is the recorded experiment implementation. Network addresses, the SSH account, and the local Python interpreter are configured at deployment.

## Components

| Component | Source |
| --- | --- |
| Kinect RGB segmentation, centroids, bottom-profile scoring and recording | [Vision](Code/outputs/franka_wave_trial_20261209/vision/) |
| SRI force/torque stream forwarding | [Sensor bridge](Code/outputs/sri_sensor_bridge.py) |
| Position and rotation search, FB-TA insertion, automatic withdrawal and CSV logging | [Franka controller](Code/outputs/franka_wave_trial_20261209/controller/) |
| Trial positioning and multi-point orchestration | [PowerShell launcher](Code/outputs/franka_wave_trial_20261209/run_tilt_force_aware_test.ps1) |
| Robot-side Cartesian velocity timing and command watchdog | [Franka Interface patch](Code/franka-interface-patch/cartesian_velocity_watchdog.patch) |
| Wave hole mask and ROI metadata | [Vision scene](Code/outputs/franka_camera_reposition_20261214/) |
| Camera-to-robot calibration used by the wave experiment | [Calibration](Code/outputs/franka_kinect_calibration_reset_20261211/calibration_result.json) |

## Setup and execution

The vision process runs on Windows with Python, NumPy, OpenCV, Azure Kinect Sensor SDK and the pykinect_azure Python package. The control computer runs Ubuntu 20.04, ROS Noetic, FrankaPy, Franka Interface, NumPy and SciPy. The SRI force/torque interface is reachable from the control computer.

The Franka Interface patch was prepared against upstream revision c18b96e6b3b65d376ca33021559c26c50a9d8ba5. It can be checked with git apply --check before applying and rebuilding the compatible robot-side interface. The complete vendor runtime is a separate dependency. The patch is accompanied by the upstream MIT license.

On the control computer, put the controller Python modules, config.json, center.json and the sensor bridge in ~/dian/franka_trial_wave_20261209. Put calibration_result.json in that directory's calibration_scene_reset_20261211 subdirectory. The launchers expect the ROS workspace at ~/franka-interface/catkin_ws/devel and the control Python interpreter at ~/anaconda3/envs/test/bin/python. Configure SSH via the local OpenSSH client.

On the Windows vision computer, set PEG_ROBOT_HOST, PEG_ROBOT_USER, PEG_VISION_HOST and PEG_SRI_HOST for the local equipment. Optionally set PEG_PYTHON to the full path of the Windows vision interpreter. The vision and force streams use TCP 5005 and 5006 respectively. The SRI bridge connects to port 4008 by default and requests the recorded 200 Hz streaming mode.

The supplied mask, calibration and center describe the original apparatus. For another setup, measure the coordinate transforms and replace the calibrated center, hole mask and ROI before using the motion entry points. The launcher uses a measured starting pose supplied as ReviewedStartM and requires a results directory for the collected trials. In the manual-mask mode the reference image is optional.

From the Code directory, after configuring the apparatus and creating a results directory, the experiment launcher accepts the following arguments. Set $reviewedStartM to the measured XYZ position in metres and $results to the existing results directory.

    .\outputs\franka_wave_trial_20261209\run_tilt_force_aware_test.ps1 -ReviewedStartM $reviewedStartM -Trials 1 -FbtaStepDeg 0.3 -FastSearch -NearMouthProfileAlignment -SurfaceXProbe -VisionScene .\outputs\franka_camera_reposition_20261214 -ResultDirectory $results

For the point 7 rotation check, use -Trials 7 and -VerifyInitialRzDeg 8. The controller directory also contains hardware-free test scripts. Run the test_*.py files with NumPy and SciPy, without starting the robot runtime.
