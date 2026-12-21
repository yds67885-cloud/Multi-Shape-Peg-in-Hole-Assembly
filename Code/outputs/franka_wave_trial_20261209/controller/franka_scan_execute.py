"""Execute the rotation scan using checked Franka motion and visual callbacks."""

import math
import time

import numpy as np

from franka_rotation_search import coarse_scan
from franka_trial_targets import translation_target


def _spin_pose(reference, angle_deg):
    angle = math.radians(angle_deg)
    c, s = math.cos(angle), math.sin(angle)
    spin = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    target = np.array(reference, copy=True)
    target[:3, :3] = reference[:3, :3] @ spin
    return target


def _pose_errors(target, actual):
    position_mm = 1000 * np.linalg.norm(actual[:3, 3] - target[:3, 3])
    relative = target[:3, :3].T @ actual[:3, :3]
    angle_deg = math.degrees(math.acos(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
    return position_mm, angle_deg


def execute_coarse_scan(reference, move_and_settle, observe_after, read_wrench, *,
                        read_pose, recover_force, coarse_stride=1, coarse_seed_deg=None,
                        scan_rotation=None, full_circle=False, read_joints=None,
                        profile_range_deg=None, adaptive_near_zero=False, wrist_move=None,
                        wrist_stride_deg=10., profile_tie_px=0.):
    """Lift, score 31 readbacks and return to the best angle at lifted height.

    move_and_settle returns (actual_pose, settled_at). observe_after accepts
    that timestamp and returns a score from a frame received after it.
    read_wrench returns (event, sensor_mz) from live, compensated force.
    """
    upward = -reference[:3, 2]
    if upward[2] < .95:
        raise RuntimeError("Rotation scan requires a near-vertical peg")
    lifted = translation_target(reference, 2.0 * upward)

    def check_wrench(*, rotating):
        event, mz = read_wrench()
        if event != "continue" or not math.isfinite(mz) or (rotating and abs(mz) >= .2):
            raise RuntimeError(f"Rotation scan inhibited by wrench: {event}, Mz={mz}")

    def checked_move(target, *, rotating=True):
        check_wrench(rotating=rotating)
        move_and_settle(target)
        deadline = time.monotonic() + 2.
        consecutive = 0
        while True:
            check_wrench(rotating=rotating)
            position_mm, angle_deg = _pose_errors(target, read_pose())
            consecutive = consecutive + 1 if position_mm <= 1. and angle_deg <= .5 else 0
            if consecutive >= 3:
                return time.monotonic()
            if time.monotonic() >= deadline:
                raise RuntimeError(f"Rotation scan did not settle: {position_mm:.3f} mm, {angle_deg:.3f} deg")
            time.sleep(.05)

    def with_force_recovery(operation):
        for attempt in range(3):
            try:
                return operation()
            except RuntimeError as exc:
                if attempt == 2 or not str(exc).startswith("SRI unavailable:"):
                    raise
                recover_force()
                print("SRI recovered during coarse scan; retrying current step", flush=True)

    def observe_angle(settled_at):
        for attempt in range(3):
            try:
                return observe_after(settled_at)
            except RuntimeError as exc:
                if attempt == 2 or str(exc) != "No fresh post-settle Kinect frame":
                    raise
                print("Coarse scan awaiting another settled frame", flush=True)

    bounded_profile = profile_range_deg is not None
    if bounded_profile:
        profile_range_deg = float(profile_range_deg)
        if full_circle or not math.isfinite(profile_range_deg) or not 0 < profile_range_deg <= 180:
            raise ValueError("Specify either a full-circle scan or a valid bounded profile scan")
    lifted_settled = with_force_recovery(lambda: checked_move(lifted, rotating=False))
    if scan_rotation is not None and not (full_circle or bounded_profile):
        lifted[:3, :3] = scan_rotation
        with_force_recovery(lambda: checked_move(lifted))
    if bounded_profile and wrist_move is not None:
        # Joint 7 is the coaxial wrist rotation. Use absolute joint targets,
        # so even a 180-degree return has an unambiguous, bounded direction.
        if read_joints is None:
            raise RuntimeError("Wrist-only coarse scan requires joint feedback")
        lifted = np.asarray(read_pose(), dtype=float).copy()
        anchor_q = np.asarray(read_joints(), dtype=float)
        if anchor_q.shape != (7,) or not np.isfinite(anchor_q).all():
            raise RuntimeError("Invalid coarse wrist anchor")
        stride=float(wrist_stride_deg)
        if not math.isfinite(stride) or stride<=0 or abs(profile_range_deg/stride-round(profile_range_deg/stride))>1e-6:
            raise ValueError("Wrist-only coarse range must be a multiple of its angular stride")
        angles = list(np.arange(-profile_range_deg,profile_range_deg+1e-6,stride))
        qmin,qmax=-2.8973+math.radians(8.),2.8973-math.radians(8.)
        if any(not qmin <= anchor_q[6]+math.radians(a) <= qmax for a in angles):
            raise RuntimeError("Requested complete coarse angle range exceeds wrist margin")
        profiles, overlaps = {}, {}
        def visit(angle):
            target_q=anchor_q.copy();target_q[6]+=math.radians(float(angle))
            target_pose=_spin_pose(lifted,angle)
            check_wrench(rotating=True)
            _,stamp=with_force_recovery(lambda:wrist_move(target_q,target_pose))
            check_wrench(rotating=True)
            pos_error,angle_error=_pose_errors(target_pose,read_pose())
            if pos_error>1. or angle_error>.5:
                raise RuntimeError(f"Wrist-only coarse angle not reached: {pos_error:.3f} mm, {angle_error:.3f} deg")
            return stamp
        for angle in angles:
            stamp=visit(angle)
            result=with_force_recovery(lambda:observe_angle(stamp)).get("rotation") or {}
            error,coverage=result.get("profile_score_px"),result.get("profile_coverage")
            overlap=result.get("coarse_score")
            if (error is None or coverage is None or overlap is None or
                    not all(math.isfinite(v) for v in (error,coverage,overlap)) or
                    error<0 or not 0<=coverage<=1 or not 0<=overlap<=1):
                raise RuntimeError(f"No valid contour score at coarse angle {angle:+.1f} degrees")
            profiles[float(angle)]=(float(error),float(coverage));overlaps[float(angle)]=float(overlap)
            print(f"Coarse wrist Rz {angle:+.1f} deg: E={error:.3f} px C={coverage:.3f}",flush=True)
        best=min(profiles,key=lambda a:(profiles[a][0],-profiles[a][1],-overlaps[a]))
        if profile_tie_px > 0.:
            # Adjacent scores within the image tolerance can describe the same fit.
            # Prefer the smallest turn from the scan reference among those matches.
            min_error = profiles[best][0]
            equivalent = [angle for angle, (error, coverage) in profiles.items()
                          if abs(angle - best) <= stride and error <= min(1.5, min_error + profile_tie_px)
                          and coverage >= .80]
            selected = min(equivalent, key=lambda a: (abs(a), profiles[a][0]), default=best)
            if selected != best:
                print(f"Coarse profile near tie: raw {best:+.1f} deg (E={min_error:.3f} px), "
                      f"selected {selected:+.1f} deg (E={profiles[selected][0]:.3f} px)", flush=True)
                best = selected
        if abs(best-angles[-1])>1e-6:
            visit(best)
        e,c=profiles[best]
        verified=(e<=1.5 and c>=.80 and best-stride in profiles and best+stride in profiles
                  and min(profiles[best-stride][0],profiles[best+stride][0])>=e+.25)
        print(f"Fast wrist coarse scan {angles[0]:+.1f} to {angles[-1]:+.1f} deg; "
              f"{len(angles)} samples; best {best:+.1f} deg; E={e:.3f} C={c:.3f}",flush=True)
        return {"best_angle_deg":best,"lifted_target":_spin_pose(lifted,best),
                "sample_count":len(angles),"scan_min_deg":angles[0],"scan_max_deg":angles[-1],
                "full_coverage":False,"requested_range_complete":True,
                "profile_verified":verified,"profile_score_px":e,"profile_coverage":c}
    if full_circle or bounded_profile:
        if read_joints is None:
            raise RuntimeError("Wide spin requires joint position feedback")
        # Franka Panda joint 7 has a 332-degree mechanical range. Track the
        # unwrapped local Z angle and reserve margin at either joint limit.
        q7_min, q7_max = -2.8973, 2.8973
        margin = math.radians(8.)
        current_angle = 0.
        last_settled = None
        scores = {}
        profiles = {}

        def best_angle():
            if profiles:
                return min(profiles, key=lambda angle: (profiles[angle][0], -profiles[angle][1], -scores[angle]))
            return max(scores, key=scores.get)

        def walk_to(angle, *, record=False):
            nonlocal current_angle, last_settled
            while abs(angle - current_angle) > 1e-6:
                step = np.clip(angle - current_angle, -10., 10.)
                q = np.asarray(read_joints(), dtype=float)
                if q.shape != (7,) or not np.isfinite(q).all():
                    raise RuntimeError("Invalid joint state during coarse spin")
                q7_target = q[6] + math.radians(float(step))
                if not q7_min + margin <= q7_target <= q7_max - margin:
                    print(f"Coarse spin joint-7 margin at {current_angle:+.1f} deg", flush=True)
                    return False
                next_angle = current_angle + float(step)
                stamp = with_force_recovery(lambda: checked_move(_spin_pose(lifted, next_angle)))
                last_settled = stamp
                actual_q = np.asarray(read_joints(), dtype=float)
                if not q7_min + margin/2 <= actual_q[6] <= q7_max - margin/2:
                    raise RuntimeError("Joint 7 approached its mechanical limit")
                current_angle = next_angle
                if record:
                    measure(current_angle, stamp)
            return True

        def measure(angle, stamp=None):
            if stamp is None:
                stamp = with_force_recovery(lambda: checked_move(_spin_pose(lifted, angle)))
            result = with_force_recovery(lambda: observe_angle(stamp)).get("rotation") or {}
            value = result.get("coarse_score")
            if value is None or not math.isfinite(value) or not 0 <= value <= 1:
                raise RuntimeError("Coarse scan frame lacks a valid score")
            scores[angle] = value
            error = result.get("profile_score_px")
            coverage = result.get("profile_coverage")
            if (error is not None and coverage is not None and math.isfinite(error)
                    and error >= 0 and math.isfinite(coverage) and 0 <= coverage <= 1):
                profiles[angle] = (float(error), float(coverage))
                print(f"Coarse Rz {angle:+.1f} deg: overlap={value:.4f}, E={error:.3f} px, C={coverage:.3f}", flush=True)
            else:
                print(f"Coarse Rz {angle:+.1f} deg: overlap={value:.4f}, profile unavailable", flush=True)

        if bounded_profile:
            # With the mechanically indexed peg, bracket the near-zero minimum
            # first. Expand to the requested ±45 degree bounds if it is unclear.
            measure(0., lifted_settled)
            if adaptive_near_zero and profile_range_deg >= 10.:
                negative_ok = walk_to(-10., record=True)
                if not walk_to(0.):
                    raise RuntimeError("The original coarse angle is no longer within joint travel")
                positive_ok = walk_to(10., record=True)
                if negative_ok and positive_ok and all(a in profiles for a in (-10.,0.,10.)):
                    e0,c0 = profiles[0.]
                    bracketed = (e0 <= 1.5 and c0 >= .80 and
                                 min(profiles[-10.][0],profiles[10.][0]) >= e0+.3)
                    if bracketed:
                        if not walk_to(0.):
                            raise RuntimeError("Verified coarse angle is no longer within joint travel")
                        print(f"Adaptive coarse bracket: 0 deg E={e0:.3f} C={c0:.3f}; both ±10 deg worse; 3 samples", flush=True)
                        return {"best_angle_deg":0.,"lifted_target":_spin_pose(lifted,0.),
                                "sample_count":len(scores),"scan_min_deg":-10.,"scan_max_deg":10.,
                                "full_coverage":False,"requested_range_complete":False,
                                "profile_verified":True,"profile_score_px":e0,"profile_coverage":c0}
                if not walk_to(0.):
                    raise RuntimeError("Cannot return to the original coarse angle")
            walk_to(-profile_range_deg, record=True)
            sweep_start = current_angle
            if not walk_to(0.):
                raise RuntimeError("The original coarse angle is no longer within joint travel")
            walk_to(profile_range_deg, record=True)
            sweep_end = current_angle
            best = best_angle()
            if not walk_to(float(best)):
                raise RuntimeError("Best coarse angle is no longer within joint travel")
            print(f"Bounded profile coarse scan {sweep_start:+.1f} to {sweep_end:+.1f} deg; "
                  f"best {best:+.1f} deg; {len(scores)} samples", flush=True)
            return {"best_angle_deg": best, "lifted_target": _spin_pose(lifted, best),
                    "sample_count": len(scores), "scan_min_deg": sweep_start,
                    "scan_max_deg": sweep_end, "full_coverage": False,
                    "requested_range_complete": (abs(sweep_start + profile_range_deg) < 1e-6
                                                 and abs(sweep_end - profile_range_deg) < 1e-6)}

        # The initial scan crosses the -180-degree boundary by a few degrees
        # when wrist travel permits, so the neighborhood of 180 is sampled.
        measure(0.)
        walk_to(-180., record=True)
        if current_angle == -180.:
            for angle in (-185., -190., -195.):
                if not walk_to(angle, record=True):
                    break
        sweep_start = current_angle
        stride, upper, refine = 10, 180, 8
        for angle in range(math.ceil(sweep_start / stride) * stride, upper+1, stride):
            if angle < current_angle:
                continue
            if not walk_to(float(angle)):
                break
            measure(float(angle), last_settled)
        sweep_end = current_angle
        best = best_angle()
        # Refine the minimum of the matched contour distance.
        for angle in range(max(math.ceil(sweep_start), int(best)-refine),
                           min(math.floor(sweep_end), int(best)+refine)+1, 2):
            if angle not in scores:
                if not walk_to(float(angle)):
                    break
                measure(float(angle), last_settled)
        best = best_angle()
        if not walk_to(float(best)):
            raise RuntimeError("Best coarse angle is no longer within joint travel")
        coverage = sweep_end - sweep_start
        print(f"Coarse Rz coverage {sweep_start:+.1f} to {sweep_end:+.1f} deg "
              f"({coverage:.1f} degrees); best {best:+.1f} deg", flush=True)
        return {"best_angle_deg": best, "lifted_target": _spin_pose(lifted, best),
                "sample_count": len(scores), "scan_min_deg": sweep_start,
                "scan_max_deg": sweep_end, "full_coverage": coverage >= 359.}

    if coarse_stride > 1:
        scores = {}

        def score(angle):
            target = _spin_pose(lifted, angle)
            stamp = with_force_recovery(lambda: checked_move(target))
            result = with_force_recovery(lambda: observe_angle(stamp)).get("rotation") or {}
            value = result.get("coarse_score")
            if value is None or not math.isfinite(value) or not 0 <= value <= 1:
                raise RuntimeError("Coarse scan frame lacks a valid score")
            scores[angle] = value

        if coarse_seed_deg is None:
            for angle in range(-15, 16, coarse_stride):
                score(angle)
        else:
            # This replay seed is specific to the repeatedly tested landing.
            for angle in (coarse_seed_deg, coarse_seed_deg - coarse_stride,
                          coarse_seed_deg + coarse_stride):
                if -15 <= angle <= 15:
                    score(angle)
            while True:
                best = max(scores, key=scores.get)
                lower = best - coarse_stride
                upper = best + coarse_stride
                neighbor = lower if best == min(scores) and lower >= -15 else None
                if best == max(scores) and upper <= 15:
                    neighbor = upper
                if neighbor is None or neighbor in scores:
                    break
                score(neighbor)
        center = max(scores, key=scores.get)
        refinement = range(max(-15, center - 2), min(15, center + 2) + 1)
        if next(reversed(scores)) > center:
            refinement = reversed(refinement)
        for angle in refinement:
            if angle not in scores:
                score(angle)
        best = max(scores, key=scores.get)
        target = _spin_pose(lifted, best)
        with_force_recovery(lambda: checked_move(target))
        return {"best_angle_deg": best, "lifted_target": target, "sample_count": len(scores)}
    scan = coarse_scan()
    command = next(scan)
    offset = 0
    while True:
        if command == "rotate_finish":
            break
        if command == "rotate_reset_min":
            offset = -15
        elif command == "rotate_add":
            offset += 1
        else:
            offset -= 1
        target = _spin_pose(lifted, offset)
        settled_at = with_force_recovery(lambda: checked_move(target))
        try:
            if command == "rotate_dec":
                command = next(scan)
            else:
                observation = with_force_recovery(lambda: observe_angle(settled_at))
                rotation = observation.get("rotation")
                if rotation is None:
                    raise RuntimeError("Kinect frame lacks a valid peg mask for coarse scan")
                command = scan.send(rotation["coarse_score"])
        except StopIteration as result:
            raise RuntimeError("Rotation scan exited before finish") from result
    try:
        next(scan)
    except StopIteration as result:
        return {"best_angle_deg": result.value, "lifted_target": _spin_pose(lifted, offset)}
    raise RuntimeError("Rotation scan did not terminate")
