"""Original FB-TA selector and online moment-history bookkeeping."""

axy=[[0,1],[2,0],[0,3],[4,0],[2,1],[2,3],[4,3],[4,1]]
target_depth=20.0

def suggest_action2(sleep_t, d_z, mx, my, d_abs_Mx, d_abs_My, last_action, if_bad, d_z_mm, d_abs_bound=0.05, *, completion_depth_mm=target_depth):
                                                                # last_action 0~7
        # 终点
        if abs(mx) <= 0.1 and abs(my) <= 0.1:
            if d_z <= -completion_depth_mm:
                return 0, 0
        # 初始化动作
        ax = 2 if my > 0.0 else 4
        ay = 1 if mx > 0.0 else 3
        if last_action is None:
            return axy.index([ax,ay])+1, 1
        # 前期顺应深度趋势
        # if -light_depth <= d_z:
        #     if abs(my) <= Mxy_small_limit and abs(mx) <= Mxy_small_limit:
        #         if if_bad:
        #             print(f"[bad]")
        #             return action_idx_return_map[last_action] + 1, 2
        #         elif d_z_mm == -0.1:
        #             print(f"[good]")
        #             return last_action + 1, 3
        # 后期顺应扭矩趋势
        last_ax, last_ay = axy[last_action]
        if last_ax == 4 or last_ax == 2:
            if d_abs_My > d_abs_bound:
                ax = (last_ax + 1) % 4 + 1
            else:
                ax = last_ax
        if last_ay == 1 or last_ay == 3:
            if d_abs_Mx > d_abs_bound:
                ay = (last_ay + 1) % 4 + 1
            else:
                ay = last_ay
        return axy.index([ax, ay]) + 1, 4


def signed_moment_changes(before, after):
    return tuple(
        abs(current) - abs(previous) if current * previous > 0 else 0.
        for current, previous in zip(after, before)
    )


class FbtaPolicy:
    def __init__(self, completion_depth_mm=target_depth):
        self.previous_action = None
        self.previous_moments = None
        self.previous_rotation_changes = None
        self.completion_depth_mm = completion_depth_mm

    def moment_changes(self, mx, my):
        """Use the last rotation's paired samples when available."""
        if self.previous_rotation_changes is not None:
            return self.previous_rotation_changes
        if self.previous_moments is None:
            return (0., 0.)
        return signed_moment_changes(self.previous_moments, (mx, my))

    def suggest(self, depth_mm, mx, my, insertion_step_mm):
        changes = self.moment_changes(mx, my)
        action, reason = suggest_action2(
            .3, depth_mm, mx, my, *changes, self.previous_action,
            False, insertion_step_mm, completion_depth_mm=self.completion_depth_mm
        )
        return action, reason

    def completed(self, action, mx, my, *, moments_after=None):
        if not 1 <= action <= 8:
            raise ValueError("Expected an issued FB-TA tilt")
        self.previous_action = action - 1
        self.previous_moments = (mx, my)
        self.previous_rotation_changes = (signed_moment_changes(self.previous_moments, moments_after)
                                          if moments_after is not None else None)
