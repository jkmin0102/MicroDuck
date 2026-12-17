"""Evaluation-driven difficulty and retention checks; no simulator imports."""
from dataclasses import asdict, dataclass
import math

STAGES = (150, 135, 120, 105, 90, 75, 60, 45, 30, 15, 0)
RETENTION = {"standing": 95., "sitting": 90., "face_down": 95.}


@dataclass
class SupineProgress:
    stage: int = 0
    retention_strikes: int = 0
    best_score: tuple | None = None
    best_checkpoint: str | None = None

    @property
    def angle(self):
        return STAGES[self.stage]

    def apply(self, params):
        params.update(face_up_roll_min=math.radians(self.angle),
                      face_up_roll_max=math.pi, face_up_flat_prob=.20)

    def observe(self, standard, flat, boundary, checkpoint):
        held = {p: round(r["final_held_pct"], 4) for p, r in standard.items()}
        retained = all(held[p] >= minimum for p, minimum in RETENTION.items())
        self.retention_strikes = 0 if retained else self.retention_strikes + 1
        # Rank only fixed evaluation distributions, never a changing boundary.
        score = (round(flat["face_up"]["final_held_pct"], 4), held["face_up"],
                 held["face_down"], held["sitting"], held["standing"])
        if retained and (self.best_score is None or score > tuple(self.best_score)):
            self.best_score, self.best_checkpoint = score, checkpoint
        before = self.stage
        if retained and boundary["face_up"]["final_held_pct"] >= 80. - 1e-4:
            self.stage = min(self.stage + 1, len(STAGES) - 1)
        return {"retained": retained, "trained_stage": before,
                "next_stage": self.stage, "next_angle_deg": self.angle,
                "stop": self.retention_strikes >= 2,
                "flat_back_held_pct": score[0], "best_checkpoint": self.best_checkpoint}

    def to_dict(self):
        return asdict(self)
