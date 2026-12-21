"""First-trial stage gate with no hardware side effects."""

from dataclasses import dataclass


@dataclass
class TrialStage:
    phase: str = "approach"
    search_enabled: bool = False

    def arrived(self):
        if self.phase != "approach":
            raise RuntimeError("Unexpected approach completion")
        self.phase = "zeroing"
        return {"signal": "arrive_upon_hole"}

    def zero_ready(self):
        if self.phase != "zeroing":
            raise RuntimeError("Unexpected force zero")
        self.phase = "seeking_surface"

    def on_force(self, event):
        if event.startswith("stop_"):
            self.phase = "stopped"
            self.search_enabled = False
            return None
        if event == "sctc_release" and self.phase in (
            "seeking_surface", "search", "inserting"
        ):
            return {"intent": "sctc_release"}
        if event == "axis_touch_hole_face" and self.phase == "seeking_surface":
            self.phase = "search"
            return {"signal": "axis_touch_hole_face"}
        return None

    def on_vision(self, message, force_current):
        if self.phase != "search" or not force_current:
            return None
        command = message.get("move_cmd")
        if command == "DQN_True":
            self.search_enabled = True
            return None
        if not self.search_enabled:
            return None
        signal = message.get("signal")
        if signal == "back":
            self.phase = "stopped"
        elif signal == "done":
            self.phase = "inserting"
            return {"intent": "start_fbta"}
        elif command in ("rotate_add", "rotate_dec"):
            return {"intent": "tool_spin_step", "move_cmd": command}
        elif command in ("w", "d,w", "d", "d,s", "s", "a,s", "a", "a,w"):
            return {"intent": "centroid_step", "move_cmd": command}
        return None
