"""Offline geometry and local-probe lifecycle checks; no robot drivers."""
import ast
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

here=Path(__file__).parent
sys.path.insert(0,str(here))
from franka_fast_search import (calibrated_fast_approach, calibrated_near_centroid_step,
                                LocalProfileTracker, NearMouthProgress, profile_value,
                                REVIEWED_CAMERA_ROTATION, REVIEWED_CAMERA_POSITION, WAVE_JACOBIAN,
                                PartialEntryRecheck, visual_search_delta, view_axis_waypoints,
                                view_axis_toward_camera, bottom_edge_search_step,
                                view_transverse_error_mm, INTERSECTION_CENTROID_DEADBAND_PX)

camera=np.eye(4);camera[:3,:3]=REVIEWED_CAMERA_ROTATION;camera[:3,3]=REVIEWED_CAMERA_POSITION
cal={"T_base_from_camera":camera}
far={"centroid_dx_px":-104.02,"centroid_dy_px":-50.07}
delta,v=calibrated_fast_approach(far,cal)
assert np.all(delta[:2]<0.) and abs(np.linalg.norm(delta)-8.5)<1e-8 and v==.0019
err=np.array([far["centroid_dx_px"],far["centroid_dy_px"]])
assert np.linalg.norm(err-WAVE_JACOBIAN@delta[:2])<np.linalg.norm(err)
middle,_=calibrated_fast_approach({"centroid_dx_px":-18.,"centroid_dy_px":-8.},cal)
assert np.linalg.norm(middle)<np.linalg.norm(delta)
assert calibrated_fast_approach({"centroid_dx_px":-8.,"centroid_dy_px":-5.},cal) is None
shifted=camera.copy();shifted[0,3]+=.01
assert calibrated_fast_approach(far,{"T_base_from_camera":shifted}) is None
print("Verified scene Jacobian, adaptive diagonal step and changed-camera fallback: PASS")

stop_frame={"overlap":.869, "guidance_overlap":.980, "profile_score_px":.762,
            "profile_coverage":.925, "bottom_dx_px":4.686, "bottom_dy_px":6.609,
            "centroid_dx_px":.230, "centroid_dy_px":-4.867,
            "intersection_dx_px":-.217, "intersection_dy_px":.304}
xy_delta = calibrated_near_centroid_step(stop_frame, cal)
expected = .65 * np.linalg.solve(WAVE_JACOBIAN, [-.217, .304]) / .15
assert np.allclose(xy_delta, .2 * expected / np.linalg.norm(expected))
assert calibrated_near_centroid_step(stop_frame,{"T_base_from_camera":shifted}) is None
bad_angle = dict(stop_frame, profile_score_px=1.18, profile_coverage=.75)
assert np.allclose(calibrated_near_centroid_step(bad_angle, cal), xy_delta)
no_angle = {key: value for key, value in stop_frame.items() if not key.startswith("profile_")}
assert np.allclose(calibrated_near_centroid_step(no_angle, cal), xy_delta)
assert calibrated_near_centroid_step(dict(bad_angle,guidance_overlap=.92),cal)[0] > 0.
assert calibrated_near_centroid_step(dict(bad_angle,guidance_overlap=.92,intersection_dy_px=-.4),cal)[0] < 0.
full_frame = dict(stop_frame, overlap=.789, guidance_overlap=.998,
                  intersection_dx_px=0., intersection_dy_px=0.)
assert np.allclose(calibrated_near_centroid_step(full_frame, cal), 0.)
assert np.any(calibrated_near_centroid_step(dict(full_frame, intersection_dx_px=.4), cal))
assert np.allclose(calibrated_near_centroid_step(dict(stop_frame, intersection_dy_px=0.), cal), 0.)
assert calibrated_near_centroid_step(dict(bad_angle, intersection_dx_px=None),cal) is None
print("Fine XY uses signed intersection feedback when the centroid offset exceeds 0.25 px: PASS")

progress = NearMouthProgress()
assert not progress.observe(np.zeros(2), .01)
for _ in range(7):
    assert not progress.observe(np.array([.000007, 0.]), .01)
assert progress.observe(np.array([.000007, 0.]), .01)
assert not progress.observe(np.zeros(2), .17)
for i in range(1, 16):
    assert not progress.observe(np.array([.00010 * i, 0.]), .17)
assert progress.observe(np.array([.0016, 0.]), .17)
print("Measured XY and measured depth catch both empty commands and no-entry motion: PASS")

from franka_first_trial_loop import FirstTrialLoop
loop = FirstTrialLoop({"fast_search":True,"near_mouth_profile_alignment":True,
                       "surface_contact_axial_fz_N":-1.,"sctc_release_threshold_N":5.}, np.eye(3))
loop.coarse_done = True
loop.stage.phase = "search"
loop.stage.search_enabled = True
request = loop.cycle(np.eye(4), np.array([0.,0.,-1.5,0.,0.,.21]),
                     {"profile_spin":True,"candidate":None,"rotation":bad_angle},
                     [0.,0.,0.], force_current=True)
assert request["intent"] == "visual_search" and not request["profile_spin"]
print("A valid intersection still reaches XY scheduling with no angle request or discrete action: PASS")

assert np.isclose(np.linalg.norm(visual_search_delta(far, cal)), 3.)
assert np.isclose(np.linalg.norm(visual_search_delta(bad_angle, cal)), .30)
assert np.isclose(np.linalg.norm(visual_search_delta(dict(bad_angle, guidance_overlap=.81,
                                                         intersection_dy_px=4.),cal)), .60)
assert np.allclose(visual_search_delta(full_frame, cal), 0.)
waypoints = view_axis_waypoints(cal)
assert np.allclose(waypoints[0], [0.,0.]) and np.allclose(waypoints[-1], [0.,0.])
assert np.max(np.linalg.norm(waypoints,axis=1)) <= 1.+1e-9
assert np.allclose(np.linalg.norm(np.diff(waypoints,axis=0),axis=1), .2)
assert np.allclose(waypoints[5], -waypoints[15])
loop.coarse_done = False
for occupancy, coarse_distance, intent in (
        (.0, 9., "coarse_scan"), (.0, 12.01, "visual_search"), (.79, 12., "coarse_scan"),
        (.80, 12.51, "visual_search"), (1., 41.44, "visual_search"),
        (.95, 8., "coarse_scan"), (.90, None, "visual_search")):
    rotation = dict(bad_angle, guidance_overlap=occupancy, centroid_error_px=coarse_distance)
    if occupancy == 0.:
        rotation["intersection_dx_px"] = None
    request = loop.cycle(np.eye(4), np.array([0.,0.,-1.5,0.,0.,0.]),
                         {"profile_spin":True,"candidate":None,"rotation":rotation},
                         [0.,0.,0.], force_current=True)
    assert request["intent"] == intent
print("Disjoint and overlapping XY, coarse rotation at 12 px, 0.3–0.6 mm fine steps, projected +/-1 mm path: PASS")
loop.coarse_done = True
for distance_px in (12., 12.01):
    rotation = dict(bad_angle, centroid_error_px=distance_px, intersection_dx_px=None)
    request = loop.cycle(np.eye(4), np.array([0.,0.,-1.5,0.,0.,0.]),
                         {"profile_spin":True, "rotation":rotation}, [0.,0.,0.], force_current=True)
    assert request["profile_spin"] == (distance_px <= 12.)

tracker=LocalProfileTracker();xy=np.zeros(2)
assert tracker.choose(xy)==1
assert not tracker.result(1,(.9,.9),(1.1,.9))
assert tracker.choose(xy)==-1
assert not tracker.result(-1,(.9,.9),(.88,.9))
assert tracker.choose(xy) is None
assert tracker.choose([.0003,0.]) is not None
assert tracker.result(1,(.9,.9),(.75,.9))
assert tracker.choose([.0003,0.])==1
print("Local score acceptance, opposite probe, convergence/deadband and XY reset: PASS")
recheck=PartialEntryRecheck(cycles=12,budget=3)
assert not recheck.observe(.8,True)
assert all(not recheck.observe(.81,True) for _ in range(11))
assert recheck.observe(.81,True)
assert not recheck.observe(.99,True)
assert all(not recheck.observe(1.4,True) for _ in range(15))
print("Partial-entry stall triggers local recheck, not spin after the depth gate: PASS")

src=(here/'franka_trial_runtime_frame_force.py').read_text(encoding="utf8")
tree=ast.parse(src)

axis = view_axis_toward_camera(cal)
across = np.array([-axis[1], axis[0]])

def edge_frame(gap_px, y):
    error = WAVE_JACOBIAN @ (4.2 * axis + y * across)
    return dict(full_frame, bottom_row_gap_px=gap_px, aperture_coverage=.94,
                guidance_overlap=.94, intersection_dx_px=error[0], intersection_dy_px=error[1])

mode, step, error = bottom_edge_search_step(edge_frame(3., .22), cal)
assert mode == "away" and np.allclose(step, -.20 * axis) and np.isclose(error, .22)
for transverse_error in (-.40, .40):
    mode, step, error = bottom_edge_search_step(edge_frame(0., transverse_error), cal)
    assert mode == "transverse" and np.allclose(step, transverse_error * across)
assert bottom_edge_search_step(edge_frame(3., 0.), cal)[0] == "away"
mode, step, _ = bottom_edge_search_step(edge_frame(-3., 0.), cal)
assert mode == "toward" and np.allclose(step, .20 * axis)
assert not np.any(bottom_edge_search_step(edge_frame(.5, 0.), cal)[1])
assert bottom_edge_search_step(edge_frame(-3.01, 0.), cal) is None
assert bottom_edge_search_step(dict(edge_frame(0., 0.), intersection_dx_px=None), cal) is None
assert bottom_edge_search_step(full_frame, cal) is None
assert bottom_edge_search_step(edge_frame(0., 0.), {"T_base_from_camera": shifted}) is None
full_overlap = dict(edge_frame(0., 0.), guidance_overlap=1., intersection_dx_px=0.,
                    intersection_dy_px=0., bottom_dx_px=None, bottom_dy_px=None)
assert bottom_edge_search_step(full_overlap, cal) is None
bottom_error = WAVE_JACOBIAN @ (-.45 * across)
full_overlap.update(bottom_dx_px=bottom_error[0], bottom_dy_px=bottom_error[1])
assert bottom_edge_search_step(full_overlap, cal)[0] == "transverse"
print("Bottom-edge gap and independent Y alignment enable a -X step at 94% coverage: PASS")
assert bottom_edge_search_step(dict(edge_frame(0., .1), lowest_row_gap_px=0), cal,
                               surface_x_probe=True)[0] == "toward"
assert bottom_edge_search_step(dict(edge_frame(-1., .1), lowest_row_gap_px=3), cal,
                               surface_x_probe=True)[0] == "aligned"
assert bottom_edge_search_step(dict(edge_frame(-1., .1), lowest_row_gap_px=4), cal,
                               surface_x_probe=True)[0] == "away"

vision_tree = ast.parse((here.parent / "vision" / "franka_perception_observe.py").read_text(encoding="utf8"))
gap_fn = next(node for node in ast.walk(vision_tree)
              if isinstance(node, ast.FunctionDef) and node.name == "bottom_row_gap")
gap_env = dict(np=np)
exec(compile(ast.Module(body=[gap_fn], type_ignores=[]), "bottom_gap", "exec"), gap_env)
hole = np.zeros((50, 50), dtype=bool)
peg = hole.copy()
hole[20:40, 10:40] = True
peg[2:37, 10:40] = True
assert gap_env["bottom_row_gap"](hole, peg) == -3.
peg[37:42, 10:40] = True
assert gap_env["bottom_row_gap"](hole, peg) == 2.
print("Three image rows above the hole measure -3 px; two below measure +2 px: PASS")

import cv2 as cv
sys.path.insert(0, str(here.parent / "vision"))
from perception_centroid_offline import (centroid_message, centroid_offset_message,
                                         centroid_regions, intersection_centroids)

observe_fn = next(node for node in ast.walk(vision_tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "observe")
observe_env = dict(gap_env, cv=cv, centroid_message=centroid_message,
                   centroid_offset_message=centroid_offset_message, centroid_regions=centroid_regions,
                   intersection_centroids=intersection_centroids,
                   rotation_observation=lambda *_: {}, peg_bottom_contour=lambda contours: contours[0])
exec(compile(ast.Module(body=[observe_fn], type_ignores=[]), "full_peg_intersection", "exec"), observe_env)
hole = np.zeros((50, 50), dtype=bool)
peg = np.zeros(hole.shape, dtype=np.uint8)
hole[20:30, 10:30] = True
peg[2:42, 18:26] = 255
preview = []
_, _, observed = observe_env["observe"](
    None, None, hole, (0, 0, 50), include_rotation=True, orange_mask=peg,
    smooth_bottom=False, contour_epsilon_px=0., intersection_guidance=True, raw_hole_guidance=True,
    preview=lambda *_, fine_guidance: preview.append(fine_guidance),
)
expected_intersection = hole & (peg > 0)
assert np.array_equal(preview[0][2], expected_intersection)
assert observed["guidance_overlap"] == .4 and observed["intersection_dx_px"] == -2.
assert observed["lowest_row_gap_px"] == 12
print("Fine guidance uses the entire peg above its bottom band; preview and control share the mask: PASS")

search = next(node for node in ast.walk(tree)
              if isinstance(node, ast.FunctionDef) and node.name == "_run_visual_search")
matched = next(node for node in ast.walk(tree)
               if isinstance(node, ast.FunctionDef) and node.name == "profile_rotation_matched")
search_env = dict(np=np, math=math, visual_search_delta=visual_search_delta,
                  bottom_edge_search_step=bottom_edge_search_step, SEARCH_DEPTH_MM=1.5,
                  profile_value=profile_value, SEARCH_LATERAL_FORCE_N=2.,
                  INTERSECTION_CENTROID_DEADBAND_PX=INTERSECTION_CENTROID_DEADBAND_PX)
exec(compile(ast.Module(body=[matched, search], type_ignores=[]), "visual_search", "exec"), search_env)
touch_reference = np.eye(4)
shallow = touch_reference.copy()
shallow[2, 3] = -.00065
search_steps = []
surface = SimpleNamespace(
    fast_calibration=cal, fast_spin_due=False, touch_reference=touch_reference,
    surface_x_start_pending=False,
    loop=SimpleNamespace(coarse_done=True, config={}), pose=lambda: shallow,
    _advance_if_unloaded=lambda: search_steps.append("descent"),
    _spiral_depth_reached=lambda pose, floor: pose[2, 3] <= floor + .00012,
    _position_xy=lambda delta, **_: search_steps.append(delta),
)
observation = {"rotation": edge_frame(2., .10)}
search_env["_run_visual_search"](surface, {}, shallow, observation)
assert len(search_steps) == 3 and search_steps[0] == search_steps[2] == "descent"
assert np.allclose(search_steps[1], np.r_[-.20 * axis, 0.])
search_steps.clear()
entered = shallow.copy()
entered[2, 3] = -.0014
surface.pose = lambda: entered
search_env["_run_visual_search"](surface, {}, shallow, observation)
assert search_steps == ["descent"]
print("Shallow XY search follows the surface without a clearance lift; measured entry cancels XY: PASS")

search_steps.clear()
surface.pose = lambda: touch_reference
surface.profile_lift_pending = False
surface.fast_spin_due = True
spin_error = WAVE_JACOBIAN @ (.10 * across)
observation["rotation"].update(profile_score_px=.8, profile_coverage=.90,
                               intersection_dx_px=spin_error[0], intersection_dy_px=spin_error[1])
search_env["_run_visual_search"](surface, {"profile_spin": True}, touch_reference, observation)
assert np.allclose(search_steps[0], np.r_[-.20 * axis, 0.]) and search_steps[1:] == ["descent"]
search_steps.clear()
surface.local_profile_tracker = SimpleNamespace(choose=lambda _: 1)
surface._lift_until_fine_unloaded = lambda **_: search_steps.append("lift") or True
surface._fast_profile_probe = lambda _observation, sign: search_steps.append(sign)
observation["rotation"]["profile_score_px"] = 1.6
observation["rotation"]["intersection_dx_px"] = 3.
search_env["_run_visual_search"](surface, {"profile_spin": True}, touch_reference, observation)
assert search_steps == ["lift", 1]
print("Matched contours skip rotation; mismatched contours can probe with a 3 px intersection error: PASS")

search_steps.clear()
surface.loop.config = {"surface_x_probe": True}
surface._run_surface_x_probe = lambda center: search_steps.append(center.copy())
observation["rotation"] = dict(edge_frame(0., .10), lowest_row_gap_px=3)
search_env["_run_visual_search"](surface, {}, touch_reference, observation)
assert np.allclose(search_steps[0], np.r_[visual_search_delta(observation["rotation"], cal), 0.])
assert search_steps[1:] == ["descent"] and not surface.surface_x_start_pending
search_steps.clear()
observation["rotation"].update(intersection_dx_px=.1, intersection_dy_px=0.)
surface._probe_view_axis_depth = lambda _floor: (search_steps.append("probe") or entered, "travel_limit")
search_env["_run_visual_search"](surface, {}, touch_reference, observation)
assert search_steps == ["probe"] and not surface.surface_x_start_pending
search_steps.clear()
surface._probe_view_axis_depth = lambda _floor: (search_steps.append("probe") or shallow, "contact")
search_env["_run_visual_search"](surface, {}, touch_reference, observation)
assert search_steps == ["probe"] and surface.surface_x_start_pending
search_steps.clear()
search_env["_run_visual_search"](surface, {}, touch_reference, observation)
assert len(search_steps) == 1 and np.allclose(search_steps[0], touch_reference[:2, 3])
print("Fine XY precedes a depth probe; only contact above entry depth unlocks the +3 px start: PASS")
search_steps.clear()
observation["rotation"] = dict(edge_frame(0., .45), lowest_row_gap_px=3)
search_env["_run_visual_search"](surface, {}, touch_reference, observation)
assert np.allclose(search_steps[0], np.r_[.45 * across, 0.]) and search_steps[1:] == ["descent"]
search_steps.clear()
observation["rotation"] = dict(full_frame, centroid_error_px=44., centroid_dx_px=4.,
                               centroid_dy_px=-44., lowest_row_gap_px=3)
for coarse_done in (False, True):
    surface.loop.coarse_done = coarse_done
    search_steps.clear()
    search_env["_run_visual_search"](surface, {}, touch_reference, observation)
    assert np.allclose(search_steps[0], np.r_[visual_search_delta(observation["rotation"], cal,
                                                                  use_intersection=False), 0.])
    assert np.isclose(np.linalg.norm(search_steps[0]), 3.)
    assert search_steps[1:] == ["descent"]
print("A centered intersection cannot stall coarse XY above 12 px before or after rotation: PASS")

surface_probe = next(node for node in ast.walk(tree)
                     if isinstance(node, ast.FunctionDef) and node.name == "_run_surface_x_probe")
class ProbeRelief(RuntimeError):
    pass

probe_env = dict(np=np, time=time, SEARCH_DEPTH_MM=1.5, ReplanAfterRelease=ProbeRelief,
                 SEARCH_LATERAL_FORCE_N=2., VIEW_AXIS_XY_TOLERANCE_M=.00008,
                 SURFACE_X_PROBE_STEPS=12, SURFACE_PROBE_STEP_MM=.20,
                 SURFACE_PROBE_Y_TOLERANCE_MM=.15, SURFACE_PROBE_Y_MAX_STEP_MM=.10, SURFACE_PROBE_Y_FRAMES=3,
                 SURFACE_PROBE_Y_CORRECTIONS=8, view_transverse_error_mm=view_transverse_error_mm)
exec(compile(ast.Module(body=[surface_probe], type_ignores=[]), "surface_x_probe", "exec"), probe_env)
center = np.array([.5904, .0471])
current_pose = np.eye(4)
current_pose[:2, 3] = center
waypoint_targets = []
pressed_at = []

def surface_move(goal, *, xy_tolerance_m):
    waypoint_targets.append(goal[:2, 3].copy())
    current_pose[:2, 3] = goal[:2, 3]
    return current_pose.copy(), "face_xy_reached"

def press_at_waypoint(floor):
    pressed_at.append(current_pose[:2, 3].copy())
    if current_pose[0, 3] <= center[0] - .0004:
        current_pose[2, 3] = floor
    return current_pose.copy(), "contact"

probe = SimpleNamespace(touch_reference=np.eye(4), pose=lambda: current_pose.copy(),
                        _spiral_depth_reached=lambda pose, floor: pose[2, 3] <= floor + .00012,
                        _move_surface_xy=surface_move, _probe_view_axis_depth=press_at_waypoint,
                        fast_calibration=cal, _observe_search=lambda _: {"rotation": edge_frame(0., 0.)},
                        wrench=lambda: np.array([0., 0., -1.5, 0., 0., 0.]), record=None)
probe_env["_run_surface_x_probe"](probe, center)
assert np.allclose(waypoint_targets, center + [[0., 0.], [-.0002, 0.], [-.0004, 0.]])
assert np.allclose(pressed_at, np.asarray(waypoint_targets)[[0, 0, 1, 1, 2]])
print("Y and bottom edges align before probing; -X waypoints stop at measured entry: PASS")

waypoint_targets.clear()
pressed_at.clear()
current_pose[:3, 3] = np.r_[center, 0.]
y_frame_errors = iter([-.08, .60, -.08])
probe._observe_search = lambda _: {
    "rotation": edge_frame(-4., next(y_frame_errors) if len(waypoint_targets) == 2 else 0.)
}
probe_env["_run_surface_x_probe"](probe, center)
assert np.allclose(waypoint_targets, center + [[0., 0.], [-.0002, 0.], [-.0002, -.0001], [-.0004, -.0001]])
assert np.allclose(pressed_at, np.asarray(waypoint_targets)[[0, 0, 1, 2, 2, 3]])
print("Three-frame median rejects a mask outlier and corrects Y before advancing X: PASS")

waypoint_targets.clear()
pressed_at.clear()
current_pose[:3, 3] = np.r_[center, 0.]
probe._observe_search = lambda _: {
    "rotation": edge_frame(0., -.09 if len(waypoint_targets) <= 5 else 0.)
}
probe_env["_run_surface_x_probe"](probe, center)
assert np.allclose(np.asarray(waypoint_targets)[:6, 0], center[0])
assert np.isclose(waypoint_targets[5][1] - center[1], -.0005)
assert np.isclose(waypoint_targets[6][0] - center[0], -.0002)
print("Converging Y can use more than three microsteps with X held: PASS")

waypoint_targets.clear()
pressed_at.clear()
current_pose[:3, 3] = np.r_[center, 0.]
clearances = []

def blocked_surface_move(goal, *, xy_tolerance_m):
    if len(waypoint_targets) == 1:
        raise ProbeRelief
    return surface_move(goal, xy_tolerance_m=xy_tolerance_m)

def move_unloaded(goal, *, rotate, view_probe_xy):
    assert not rotate and view_probe_xy
    assert np.allclose(goal[:2, 3], center + [-.0002, 0.])
    pose, _ = surface_move(goal, xy_tolerance_m=.00005)
    return pose, 0.

probe._move_surface_xy = blocked_surface_move
probe._observe_search = lambda _: {"rotation": edge_frame(0., 0.)}
probe._lift_until_fine_unloaded = lambda *, min_clearance_m: clearances.append(min_clearance_m) or True
probe._move_with_velocity = move_unloaded
probe_env["_run_surface_x_probe"](probe, center)
assert clearances == [.00035] and np.allclose(pressed_at, np.asarray(waypoint_targets)[[0, 0, 1, 1, 2]])
print("A blocked waypoint retries at minimal clearance and probes the same XY: PASS")

method = next(node for node in ast.walk(tree)
              if isinstance(node, ast.FunctionDef) and node.name == "_finish_coarse_profile")
finish_env = {}
exec(compile(ast.Module(body=[method], type_ignores=[]), "coarse_finish", "exec"), finish_env)
finish_coarse = finish_env["_finish_coarse_profile"]
scan_calls = []
runtime = SimpleNamespace(
    fast_search=True, near_mouth_profile_alignment=True, local_profile_ready=False,
    fast_spin_due=True, profile_verified=False, initial_fine_deferred=False,
    loop=SimpleNamespace(config={"coarse_then_fine": True}),
    _align_profile_spin_lifted=lambda: scan_calls.append("full scan"),
)
finish_coarse(runtime, {"profile_spin": True, "rotation": {"overlap": .81}})
assert runtime.local_profile_ready and not runtime.fast_spin_due
assert not runtime.profile_verified and not runtime.initial_fine_deferred and not scan_calls
runtime.near_mouth_profile_alignment = False
runtime.local_profile_ready = False
finish_coarse(runtime, {"profile_spin": True, "rotation": {"overlap": .77}})
assert runtime.initial_fine_deferred and not runtime.local_profile_ready and not scan_calls
finish_coarse(runtime, {"profile_spin": True, "rotation": {"overlap": .81}})
assert scan_calls == ["full scan"]
print("Fast near-mouth mode skips the initial fine sweep; legacy scan paths remain available: PASS")

method=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=="_fast_profile_probe")
class ReplanAfterRelease(Exception):pass
class ProfilePoseNotSettled(Exception):pass
env={"math":math,"np":np,"profile_value":profile_value,
     "ReplanAfterRelease":ReplanAfterRelease,"ProfilePoseNotSettled":ProfilePoseNotSettled,
     "time":SimpleNamespace(monotonic=lambda:0.)}
exec(compile(ast.Module(body=[method],type_ignores=[]),"local_probe","exec"),env)
class Mock:
    _fast_profile_probe=env["_fast_profile_probe"]
    def __init__(self,new_score,mode="normal"):
        self.current=np.eye(4);self.current[:3,:3]=np.diag([1.,-1.,-1.])
        self.servo=SimpleNamespace(fa=SimpleNamespace(get_joints=lambda:np.zeros(7)))
        self.local_profile_tracker=LocalProfileTracker()
        self.new_score=new_score;self.mode=mode
        self.turns=[];self.advances=0;self.captures=0
    def pose(self):return self.current.copy()
    def _service_search_motion(self):pass
    def _move_with_velocity(self,goal,**kwargs):
        self.turns.append(goal.copy())
        assert kwargs["local_search_spin"]
        if self.mode=="jam":raise ReplanAfterRelease()
        if self.mode=="hard":raise RuntimeError("stop_hard_force")
        self.current=goal.copy()
        return self.pose(),0.
    def _stationary_profile_frame(self):
        self.captures+=1
        score=.95 if self.captures==1 else self.new_score
        return {"rotation":{"profile_score_px":score,"profile_coverage":.9}}, self.pose()
    def _advance_if_unloaded(self):self.advances+=1
initial={"rotation":{"profile_score_px":.95,"profile_coverage":.9}}
m=Mock(.7);start=m.pose();m._fast_profile_probe(initial,1)
assert len(m.turns)==1 and m.advances==1
actual_turn = Rotation.from_matrix(start[:3,:3].T @ m.turns[0][:3,:3]).as_rotvec(degrees=True)
assert np.allclose(actual_turn, [0.,0.,1.])
m=Mock(1.2);start=m.pose();m._fast_profile_probe(initial,-1)
assert len(m.turns)==2 and np.allclose(m.pose(),start) and m.advances==1
actual_turn = Rotation.from_matrix(start[:3,:3].T @ m.turns[0][:3,:3]).as_rotvec(degrees=True)
assert np.allclose(actual_turn, [0.,0.,-1.])
m=Mock(.7)
m.servo.fa.get_joints = lambda: np.r_[np.zeros(6), 2.745]
m._fast_profile_probe(initial,1)
assert not m.turns and not m.advances
m=Mock(.7,"jam")
try:m._fast_profile_probe(initial,1)
except ReplanAfterRelease:pass
assert m.profile_lift_pending and m.advances==0 and len(m.turns)==1
m=Mock(.7,"hard")
try:m._fast_profile_probe(initial,1)
except RuntimeError as exc:assert "stop_hard_force" in str(exc)
else:raise AssertionError("Hard safety event must propagate")
assert len(m.turns)==1 and m.advances==0
print("One physical probe, reject/restore, jam recovery and hard stop: PASS")

capture_method = next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef)
                      and x.name=="_stationary_profile_frame")
class CaptureClock:
    def __init__(self):
        self.now = 0.
    def monotonic(self):
        return self.now
    def sleep(self, seconds):
        self.now += seconds
capture_clock = CaptureClock()
capture_env = {"np":np,"math":math,"time":capture_clock,"ProfilePoseNotSettled":ProfilePoseNotSettled}
exec(compile(ast.Module(body=[capture_method],type_ignores=[]),"stationary_frame","exec"),capture_env)
class Capture:
    _stationary_profile_frame = capture_env["_stationary_profile_frame"]
    def __init__(self):
        self.current = np.eye(4)
        self.asked = []
        self.zero_calls = 0
        self.velocity_search = SimpleNamespace(active=True, stop=self.stop_velocity)
        self.servo = SimpleNamespace(dynamic_active=False)
        self.inputs = SimpleNamespace(observe_after=self.observe_after)
    def stop_velocity(self):
        self.velocity_search.active = False
    def pose(self):
        return self.current.copy()
    def _service_search_motion(self):
        self.zero_calls += 1
    def observe_after(self, stamp, *, timeout, service_motion):
        assert not self.velocity_search.active
        self.asked.append(stamp)
        service_motion()
        if len(self.asked) == 1:
            self.current[0,3] += .00012
            service_motion()
            raise AssertionError("A drifting acquisition cannot reach scoring")
        service_motion()
        return {"rotation":{"profile_score_px":.8}}
capture = Capture()
accepted_frame, measured = capture._stationary_profile_frame()
assert accepted_frame["rotation"]["profile_score_px"] == .8 and measured[0,3] == .00012
assert len(capture.asked) == 2 and capture.asked[0] >= .12 and capture.asked[1] - capture.asked[0] >= .12
assert capture.zero_calls > 20
print("Rz scoring waits for measured stability and retriggers acquisition if the pose drifts: PASS")

# Pending orientation restores before any further insertion/XY step.
from franka_trial_targets import translation_target
method=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=="_recover_pending_fast_profile")
env.update({"translation_target":translation_target,"SEARCH_DEPTH_MM":1.5,
            "VELOCITY_DEPTH_TOLERANCE_MM":.12,"INSERTION_LATERAL_FORCE_N":3.})
exec(compile(ast.Module(body=[method],type_ignores=[]),"restore_probe","exec"),env)
class Recovery:
    _recover_pending_fast_profile=env["_recover_pending_fast_profile"]
    def __init__(self,depth_mm=.4,lateral=0.):
        self.current=np.eye(4);self.current[:3,:3]=np.diag([1.,-1.,-1.])
        self.touch_reference=self.current.copy();self.touch_reference[2,3]=.034
        self.current[2,3]=.034-depth_mm/1000
        self.profile_pending_rotation=self.current[:3,:3].copy()
        self.profile_lift_pending=True
        self.near_mouth_profile_alignment=False
        self.fast_profile_rescore=False
        self.local_profile_tracker=LocalProfileTracker()
        self.lateral=lateral;self.trace=[]
    def pose(self):return self.current.copy()
    def _force_state(self,pose=None):
        pressure=2. if self.current[2,3]<.0342 else 0.
        sensor=np.array([self.lateral,0.,-pressure,0.,0.,0.])
        return "continue",sensor,sensor
    def _axial_contact(self,fz):return fz<=-1.
    def _ordinary_lateral_peak(self,sensor,base):return max(abs(sensor[:2]))
    def _unload_insertion_lateral(self):self.trace.append("unload");return "unloaded"
    def _lift_until_fine_unloaded(self):
        self.trace.append("axial clear")
        self.current[2,3]=.0342
        return True
    def _restore_lifted_profile_rotation(self,rotation):
        assert self.current[2,3]>=.0342
        self.trace.append("restore angle")
    def _align_profile_spin_lifted(self,local=False):
        assert local and self.current[2,3]>=.0342
        self.trace.append("five-angle scan")
    def _advance_if_unloaded(self):self.trace.append("recontact")
m=Recovery(.4);m._recover_pending_fast_profile()
assert m.trace==["axial clear","restore angle","recontact"] and m.profile_pending_rotation is None
m=Recovery(.8);m.fast_profile_rescore=True;m._recover_pending_fast_profile()
assert m.trace==["axial clear","restore angle","five-angle scan","recontact"] and not m.fast_profile_rescore
m=Recovery(.4,3.1);m._recover_pending_fast_profile()
assert m.trace==["unload"] and m.profile_pending_rotation is not None
m=Recovery(1.5)
try:m._recover_pending_fast_profile()
except RuntimeError as exc:assert "Unexpected entry" in str(exc)
else:raise AssertionError("Engaged peg must not be rotated")
assert not m.trace
print("Pending orientation priority: lateral relief, measured axial clearance, restoration, then recontact: PASS")

# The actual fine-lift loop is force-terminated, with a small geometric floor.
method=next(x for x in ast.walk(tree) if isinstance(x,ast.FunctionDef) and x.name=="_lift_until_fine_unloaded")
class LiftClock:
    def __init__(self):self.t=0.
    def monotonic(self):return self.t
    def sleep(self,dt):self.t+=dt
clock=LiftClock()
env.update({"time":clock,"FINE_ZERO_AXIAL_N":.2,"FINE_ZERO_LATERAL_N":1.,"FINE_CLEAR_FRAMES":5})
exec(compile(ast.Module(body=[method],type_ignores=[]),"zero_force_lift","exec"),env)
class Lift:
    _lift_until_fine_unloaded=env["_lift_until_fine_unloaded"]
    def __init__(self,depth_mm,side=0.):
        self.T=np.eye(4); self.T[:3,:3]=np.diag([1.,-1.,-1.])
        self.T[2,3]=.034-depth_mm/1000
        self.initial_z=self.T[2,3]
        self.touch_reference=self.T.copy();self.touch_reference[2,3]=.034
        self.fast_profile_rescore=False
        self.side=side; self.zero=np.zeros(6)
        self.velocity_search=SimpleNamespace(active=True,start=lambda:None,send=self.send)
        self.inputs=SimpleNamespace(force_since=self.frames)
    def pose(self):return self.T.copy()
    def wrench(self):
        # Force may be zero while still in the bore, especially partial entry.
        fz=0. if self.T[2,3]>=self.initial_z+.00003 else -2.
        return np.array([self.side,0.,fz,0.,0.,0.])
    def _force_state(self,pose=None):
        w=self.wrench();return "continue",w,w
    def _ordinary_lateral_peak(self,sensor,base):return max(abs(sensor[:2]))
    def frames(self,cursor):
        return [(clock.t,self.wrench()/10.)] if clock.t>cursor else []
    def send(self,cmd):
        assert np.all(cmd[:2]==0.) and np.all(cmd[3:]==0.)
        self.T[:3,3]+=np.asarray(cmd[:3])*.01
clock.t=0.;m=Lift(.1)
assert m._lift_until_fine_unloaded()
assert .00019<=m.T[2,3]-m.initial_z<.00025
clock.t=0.;m=Lift(.8)
assert m._lift_until_fine_unloaded()
assert .0342<=m.T[2,3]<.03425  # zero force alone cannot permit in-hole rotation
clock.t=0.;m=Lift(.1,3.1)
assert not m._lift_until_fine_unloaded() and m.T[2,3]==m.initial_z
print("Near-zero force and measured minimal clearance; partial engagement and lateral gate: PASS")
