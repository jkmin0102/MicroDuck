"""Run the unchanged robustness scenarios with an opt-in persistent-tilt switch.

All base evaluator CLI flags apply. Baseline models/environment remain hash-checked.
Only this process is patched; shared baseline source and defaults are untouched.
"""
from dataclasses import asdict
from pathlib import Path
import shutil
import evaluate_recovery_robustness as evaluation
from recovery_switch_candidate import PersistentTiltSwitch, PersistentTiltConfig, capture_with_persistent_timer

BasePolicy = evaluation.VectorPolicy


class CandidatePolicy(BasePolicy):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.switch = PersistentTiltSwitch(self.raw.num_envs, self.raw.device, self.raw.step_dt, self.switch.cfg)


def main():
    write = evaluation.write_json
    def write_candidate(path, value):
        if path.name == 'manifest.json':
            value['candidate_switch'] = asdict(PersistentTiltConfig())
            value['candidate_note'] = 'Hard gates unchanged. Persistent tilt only active in WALK. Old snapshots start the new timer at zero.'
            for file in (Path(__file__), Path(__file__).with_name('recovery_switch_candidate.py')):
                value['scripts'][file.name] = evaluation.sha256(file)
                shutil.copy2(file, path.parent / 'source' / file.name)
        write(path, value)
    evaluation.VectorPolicy = CandidatePolicy
    evaluation.capture = capture_with_persistent_timer
    evaluation.write_json = write_candidate
    evaluation.main()


if __name__ == '__main__':
    main()
