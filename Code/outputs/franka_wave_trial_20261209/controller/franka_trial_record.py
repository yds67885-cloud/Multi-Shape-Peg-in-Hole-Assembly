"""Append measured insertion samples in the original Group CSV format."""
import csv
from pathlib import Path

from scipy.spatial.transform import Rotation


class TrialRecord:
    columns = "step stage x y z rx ry rz fx fy fz mx my mz".split()

    def __init__(self, path):
        path = Path(path)
        if path.exists() and path.stat().st_size:
            with path.open(newline="", encoding="utf-8-sig") as existing:
                if next(csv.reader(existing)) != self.columns:
                    raise ValueError("Existing trial CSV has an incompatible header")
        self.stream = path.open("a", newline="", encoding="utf-8")
        self.writer = csv.writer(self.stream)
        if self.stream.tell() == 0:
            self.writer.writerow(self.columns)
        self.step = 0

    def sample(self, stage, pose, wrench):
        self.step += 1
        angles = Rotation.from_matrix(pose[:3, :3]).as_euler("xyz", degrees=True)
        self.writer.writerow([self.step, stage, *(pose[:3, 3] * 1000), *angles, *wrench])
        self.stream.flush()

    def close(self):
        self.stream.close()
