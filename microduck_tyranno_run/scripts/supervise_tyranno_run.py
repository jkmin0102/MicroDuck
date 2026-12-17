"""Evaluate saved Tyranno policies and publish the strongest demonstrated run."""

import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

from train_tyranno_run import BASELINE


def write_json(path, content):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(content, indent=2))
    temporary.replace(path)


def copy_artifacts(root, candidate):
    demo = root / candidate["demo"]
    for source, name in ((Path(candidate["checkpoint"]), "best.pt"), (demo / "policy.onnx", "policy.onnx"),
                         (demo / "run.mp4", "run.mp4")):
        temporary = root / f"{name}.tmp"
        shutil.copy2(source, temporary)
        temporary.replace(root / name)


def flight_worlds(result):
    return result.get("worlds_with_at_least_two_flight_landings_physics_rate",
                      result["worlds_with_at_least_two_flight_landings"])


def qualifies(idle, result):
    batch = result["trials"]
    return (idle["resumed_stand"] / idle["trials"] >= .9
            and result["stable_worlds"] / batch >= .9 and result["resumed_stand"] / batch >= .9
            and result["median_forward_m_s"] >= .24 and 3. <= result["median_forward_lean_degrees"] <= 9.
            and flight_worlds(result) / batch >= .5)


def speed_score(idle, result):
    batch = result["trials"]
    stable = result["stable_worlds"] / batch
    stop = result["resumed_stand"] / batch
    idle_ok = idle["resumed_stand"] / idle["trials"]
    travel = result["median_forward_m_s"]
    lean = result["median_forward_lean_degrees"]
    flights = flight_worlds(result) / batch
    score = (2. * stable + stop + .7 * idle_ok + 4. * min(travel, .43)
             + .65 * flights - .06 * abs(lean - 6.) - 3. * result["median_lateral_m_s"])
    return qualifies(idle, result), min(idle_ok, stable, stop) >= .9, round(score, 6)


def choose_speed(*evaluations):
    ranked = []
    for key in set.intersection(*(set(evaluation) for evaluation in evaluations)):
        speed = float(key)
        if speed < .25:
            continue
        scores = [speed_score(evaluation["0.00"], evaluation[key]) for evaluation in evaluations]
        ranked.append((*(min(component) for component in zip(*scores)), speed))
    return max(ranked)


def rank(candidate):
    return candidate["qualified"], candidate.get("safe", False), candidate["score"]


def refinement_for(best):
    result = best.get("validation", {}).get(f"{best['recommended_command_m_s']:.2f}", best["metrics"])
    if min(result["stable_worlds"], result["resumed_stand"]) / result["trials"] < .9:
        return "stability"
    if result["median_forward_m_s"] < .24:
        return "pace"
    if not 3. <= result["median_forward_lean_degrees"] <= 9.:
        return "lean"
    return "flight_takeoff"


def evaluate(output, checkpoint, seed, worlds=12, speed=None):
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("evaluate_tyranno_run.py")),
           "--checkpoint", str(checkpoint), "--output", str(output),
           "--seed", str(seed), "--worlds", str(worlds)]
    if speed is not None:
        cmd += ["--video", "--video-speed", str(speed), "--export-onnx"]
    with output.with_suffix(".log").open("w") as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    return json.loads((output / "results.json").read_text())["results"]


def report(root, best, iteration, error=None):
    status = "진행 중"
    if (root / "complete.json").exists():
        status = "검증 완료" if best and best["qualified"] else "학습 완료 · 반복 이륙 목표 미충족"
    lines = ["# 티라노 달리기 학습", "", f"상태 **{status}** · 최근 평가 {iteration}회", ""]
    if best:
        result = best["metrics"]
        demo = best.get("demo")
        lines += [f"선택된 체크포인트 **{best['updates']}회** · {best.get('branch', '주 학습')}",
                  f"- 전진 속도 명령 {best['recommended_command_m_s']:.2f}m/s · 실측 중앙값 {result['median_forward_m_s']:.3f}m/s",
                  f"- 몸통 전방 기울기 {result['median_forward_lean_degrees']:.1f}°",
                  f"- 전 구간 균형 유지 {result['stable_worlds']}/{result['trials']} · 정지 복귀 {result['resumed_stand']}/{result['trials']}",
                  f"- 양발 이륙 후 반대쪽 발에 착지한 동작을 2번 이상 보인 경우 {flight_worlds(result)}/{result['trials']}",
                  f"- 달리기 판정 기준 충족 {'예' if best['qualified'] else '아직 미충족'}", ""]
        if demo:
            lines.append(f"[영상](run.mp4) · [ONNX](policy.onnx) · [재검증 지표]({demo}/results.json)")
    if error:
        lines += ["", f"최근 작업 메시지 {error}"]
    lines += ["", "팔과 두 꼬리 서보를 중립에 둔 793g 모델로 평가했습니다. 머리 외장 충돌 형상은 포함했고 외장 추가 질량은 반영하지 않았습니다. 같은 시드의 후보 평가와 새 시드의 영상 검증을 각각 보존합니다."]
    temporary = root / "report.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(root / "report.md")


def retry_training(args, source, folder, updates, refinement=None, smoke=False):
    command = [sys.executable, "-u", str(Path(__file__).with_name("train_tyranno_run.py")),
               "--output", str(folder), "--num-envs", str(64 if smoke else args.envs), "--iterations", str(updates),
               "--save-every", str(args.save_every)]
    if source is not None:
        command += ["--resume", str(source)]
    if refinement is not None:
        command += ["--refinement", refinement]
    with folder.with_suffix(".log").open("w") as log:
        return subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--iterations", type=int, default=3600)
    parser.add_argument("--envs", type=int, default=1024)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--refine-updates", type=int, default=1200)
    parser.add_argument("--alternate", type=Path)
    parser.add_argument("--initial-checkpoint", type=Path)
    parser.add_argument("--initial-refinement", choices=("stability", "lean", "pace", "flight", "flight_takeoff"))
    parser.add_argument("--label", default="주 학습")
    args = parser.parse_args()
    root = args.output.resolve()
    evaluations = root / "evaluations"
    evaluations.mkdir(exist_ok=True)
    best = json.loads((root / "best.json").read_text()) if (root / "best.json").exists() else None
    if best and "demo" in best:
        copy_artifacts(root, best)
    done = {int(file.stem.split("_")[-1]) for file in evaluations.glob("scored_*.json")}
    last_iteration = max(done, default=0)
    refinement_path = root / "refinement.json"
    refinement = json.loads(refinement_path.read_text()) if refinement_path.exists() else None
    target_iteration = refinement["target"] if refinement else args.iterations
    report(root, best, last_iteration)
    recovery = None
    failures = 0

    def score(updates, checkpoint):
        nonlocal best, last_iteration
        folder = evaluations / f"update_{updates:05d}"
        if not (folder / "results.json").exists():
            if folder.exists():
                folder.rename(folder.with_name(f"{folder.name}_failed_{time.time_ns()}"))
            results = evaluate(folder, checkpoint, seed=101)
        else:
            results = json.loads((folder / "results.json").read_text())["results"]
        primary_rank = choose_speed(results)
        validation = None
        if best is None or primary_rank[:3] > rank(best):
            folder = evaluations / f"holdout_{updates:05d}"
            if (folder / "results.json").exists():
                validation = json.loads((folder / "results.json").read_text())["results"]
            else:
                if folder.exists():
                    folder.rename(folder.with_name(f"{folder.name}_failed_{time.time_ns()}"))
                validation = evaluate(folder, checkpoint, seed=211, worlds=16)
        qualified, safe, rating, speed = choose_speed(results, validation) if validation else primary_rank
        candidate = {"updates": updates, "checkpoint": str(checkpoint), "qualified": qualified and validation is not None,
                     "safe": safe and validation is not None, "score": rating, "recommended_command_m_s": speed,
                     "metrics": results[f"{speed:.2f}"], "branch": args.label}
        if validation:
            candidate["validation"] = validation
        if validation and (best is None or rank(candidate) > rank(best)):
            demo = evaluations / f"demo_{updates:05d}_{time.time_ns()}"
            try:
                evaluate(demo, checkpoint, seed=211, worlds=16, speed=speed)
                candidate["demo"] = str(demo.relative_to(root))
                copy_artifacts(root, candidate)
            except subprocess.CalledProcessError as exc:
                print(f"Demo failed: {exc}", flush=True)
            best = candidate
            write_json(root / "best.json", best)
        done.add(updates)
        last_iteration = max(last_iteration, updates)
        write_json(evaluations / f"scored_{updates:05d}.json", candidate)
        print(f"Evaluated {updates}: {rating}, validation qualified={candidate['qualified']}", flush=True)
        report(root, best, last_iteration)

    if 0 not in done:
        score(0, BASELINE / "walk.pt")

    while True:
        if args.alternate is not None and (args.alternate / "best.json").is_file():
            candidate = json.loads((args.alternate / "best.json").read_text())
            if "demo" in candidate and (best is None or rank(candidate) > rank(best)):
                candidate["demo"] = str((args.alternate.resolve() / candidate["demo"]).relative_to(root))
                copy_artifacts(root, candidate)
                best = candidate
                write_json(root / "best.json", best)
                report(root, best, last_iteration)
                print(f"Selected alternative at {best['updates']}: {best['score']}", flush=True)
        folders = [root / "main", *sorted(root.glob("resume_*"))]
        checkpoints = {}
        for folder in folders:
            for path in folder.glob("model_*.pt"):
                match = re.fullmatch(r"model_(\d+)\.pt", path.name)
                if match and path.stat().st_size > 1_000_000:
                    completed = int(match[1]) + 1
                    checkpoints[completed] = path
        for updates, checkpoint in sorted(checkpoints.items()):
            if updates in done or updates == 1:
                continue
            try:
                score(updates, checkpoint)
            except subprocess.CalledProcessError as exc:
                report(root, best, last_iteration, error=str(exc))
                print(f"Evaluation at {updates} will retry: {exc}", flush=True)
                break
        finished = [json.loads((folder / "complete.json").read_text()) for folder in folders
                    if (folder / "complete.json").exists()]
        training_done = any(int(Path(record["checkpoint"]).stem.split("_")[-1]) + 1 >= target_iteration
                            for record in finished)
        if training_done and target_iteration in done:
            assert best is not None
            if not best["qualified"] and refinement is None and args.refine_updates > 0:
                mode = refinement_for(best)
                smoke = retry_training(args, checkpoints[target_iteration], root / "refinement_smoke", 5,
                                       refinement=mode, smoke=True)
                if smoke.wait() == 0:
                    refinement = {"mode": mode, "target": target_iteration + args.refine_updates}
                    write_json(refinement_path, refinement)
                    target_iteration = refinement["target"]
                    report(root, best, last_iteration, error=f"검증 결과에 따라 {mode} 보정 학습을 시작했습니다.")
                    continue
                report(root, best, last_iteration, error=f"{mode} 보정 스모크 테스트가 실패했습니다.")
            if "demo" not in best:
                demo = evaluations / f"demo_final_{time.time_ns()}"
                evaluate(demo, Path(best["checkpoint"]), seed=211, worlds=16, speed=best["recommended_command_m_s"])
                best["demo"] = str(demo.relative_to(root))
                write_json(root / "best.json", best)
            copy_artifacts(root, best)
            write_json(root / "complete.json", best)
            report(root, best, last_iteration)
            return

        active = subprocess.run(["tmux", "has-session", "-t", args.session], capture_output=True).returncode == 0
        active |= recovery is not None and recovery.poll() is None
        if not training_done and not active:
            if failures >= 2:
                report(root, best, last_iteration, error="학습이 두 번 중단됐습니다. 재시작 로그와 마지막 체크포인트를 보존했습니다.")
                raise RuntimeError("Training stopped after two recovery attempts")
            updates = max(checkpoints, default=0)
            source = checkpoints.get(updates)
            if source is None and args.initial_checkpoint is not None:
                source = args.initial_checkpoint
                updates = int(source.stem.split("_")[-1]) + 1
            failures += 1
            folder = root / f"resume_{time.time_ns()}"
            recovery = retry_training(args, source, folder, max(1, target_iteration - updates),
                                      refinement=refinement["mode"] if refinement else args.initial_refinement)
        time.sleep(15)


if __name__ == "__main__":
    main()
