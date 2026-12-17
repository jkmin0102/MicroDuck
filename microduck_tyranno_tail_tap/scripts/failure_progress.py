"""Checkpoint selection on validation; original skills must be retained."""
from dataclasses import dataclass, asdict

THRESHOLDS = {"standing": 95., "sitting": 90., "face_down": 95., "face_up": 95., "flat_back": 95.}


@dataclass
class FailureProgress:
    strikes: int = 0
    best_checkpoint: str | None = None
    best_score: tuple | None = None

    def observe(self, result, checkpoint, baseline=False):
        retained = all(round(result["retention"][world][pose], 4) >= threshold
                       for world in ("original", "connection_physics") for pose, threshold in THRESHOLDS.items())
        if not baseline:
            self.strikes = 0 if retained else self.strikes + 1
        val = result["snapshot_validation"]
        score = (val["stalled"]["final_standing_pct"], val["entry"]["final_standing_pct"])
        if retained and (self.best_score is None or score > tuple(self.best_score)):
            self.best_score, self.best_checkpoint = score, checkpoint
        return {"retained": retained, "stop": self.strikes >= 2,
                "validation_score": score, **asdict(self)}
