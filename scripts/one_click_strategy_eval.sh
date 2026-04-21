#!/usr/bin/env bash
set -euo pipefail

# One-click runner for six blue-policy evaluation jobs.
# It submits, polls, downloads artifacts, verifies episode counts,
# and writes a README + manifest under the output directory.
#
# Usage:
#   bash scripts/one_click_strategy_eval.sh --episodes 800 --have-sun false
#   bash scripts/one_click_strategy_eval.sh --episodes 200 --have-sun true
#
# Optional:
#   --output-dir /absolute/path/to/output_dir
#   --conda-env marl_ray_310_local
#   --project-dir examples/stable_v2_demo
#   --temp-workspace /tmp/ht_exp_submit

EPISODES=""
HAVE_SUN="false"
OUTPUT_DIR=""
CONDA_ENV="marl_ray_310_local"
PROJECT_DIR="examples/stable_v2_demo"
TEMP_WORKSPACE="/tmp/ht_exp_submit"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --episodes)
      EPISODES="${2:-}"
      shift 2
      ;;
    --have-sun)
      HAVE_SUN="${2:-}"
      shift 2
      ;;
    --output-dir)
      OUTPUT_DIR="${2:-}"
      shift 2
      ;;
    --conda-env)
      CONDA_ENV="${2:-}"
      shift 2
      ;;
    --project-dir)
      PROJECT_DIR="${2:-}"
      shift 2
      ;;
    --temp-workspace)
      TEMP_WORKSPACE="${2:-}"
      shift 2
      ;;
    *)
      echo "Unknown argument: $1"
      exit 1
      ;;
  esac
done

if [[ -z "$EPISODES" ]]; then
  echo "Missing required argument: --episodes <positive integer>"
  exit 1
fi

if ! [[ "$EPISODES" =~ ^[0-9]+$ ]] || [[ "$EPISODES" -le 0 ]]; then
  echo "Invalid --episodes: $EPISODES"
  exit 1
fi

if [[ "$HAVE_SUN" != "true" && "$HAVE_SUN" != "false" ]]; then
  echo "Invalid --have-sun: $HAVE_SUN"
  echo "Allowed: true, false"
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SCRIPTS_DIR="$ROOT_DIR/scripts"
SRC_DIR="$ROOT_DIR/src"
EXAMPLES_DIR="$ROOT_DIR/examples/stable_v2_demo"

if [[ -z "$OUTPUT_DIR" ]]; then
  if [[ "$HAVE_SUN" == "true" ]]; then
    OUTPUT_DIR="$ROOT_DIR/策略${EPISODES}_havesun"
  else
    OUTPUT_DIR="$ROOT_DIR/策略${EPISODES}_nosun"
  fi
fi

if [[ ! -d "$EXAMPLES_DIR" ]]; then
  echo "Missing examples directory: $EXAMPLES_DIR"
  exit 1
fi

if [[ ! -x "$SCRIPTS_DIR/rayexp" ]]; then
  echo "Missing executable rayexp launcher: $SCRIPTS_DIR/rayexp"
  exit 1
fi

echo "[1/6] Preparing temp workspace: $TEMP_WORKSPACE"
rm -rf "$TEMP_WORKSPACE"
mkdir -p "$TEMP_WORKSPACE/examples"
rsync -a --exclude "artifacts/" --exclude "outputs/" "$SCRIPTS_DIR" "$TEMP_WORKSPACE/"
rsync -a "$SRC_DIR" "$TEMP_WORKSPACE/"
rsync -a --exclude "artifacts/" --exclude "outputs/" "$EXAMPLES_DIR" "$TEMP_WORKSPACE/examples/"

echo "[2/6] Running submit/poll/download pipeline (episodes=$EPISODES, have_sun=$HAVE_SUN)"
python - <<'PY' "$ROOT_DIR" "$TEMP_WORKSPACE" "$CONDA_ENV" "$PROJECT_DIR" "$OUTPUT_DIR" "$EPISODES" "$HAVE_SUN"
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

root = Path(sys.argv[1])
workspace = Path(sys.argv[2])
conda_env = sys.argv[3]
project_dir = sys.argv[4]
out_root = Path(sys.argv[5])
episodes = int(sys.argv[6])
have_sun = sys.argv[7].lower() == "true"

base_exp_map = [
    ("satellite_greedy_impulse_v1", "experiments/eval_single_blue_800eps_greedy.yaml", "greedy"),
    ("satellite_random_impulse_v1", "experiments/eval_single_blue_800eps_random.yaml", "random"),
    ("satellite_distance_switch_v1", "experiments/eval_single_blue_800eps_distance_switch.yaml", "distance_switch"),
    ("satellite_tangential_escape_v1", "experiments/eval_single_blue_800eps_tangential.yaml", "tangential"),
    ("satellite_greedy_tangential_mixture_v1", "experiments/eval_single_blue_800eps_mixture.yaml", "mixture"),
    ("satellite_velocity_aware_escape_v1", "experiments/eval_single_blue_800eps_velocity_aware.yaml", "velocity_aware"),
]

out_root.mkdir(parents=True, exist_ok=True)

env = os.environ.copy()
env["RAY_RUNTIME_ENV_TEMPORARY_REFERENCE_EXPIRATION_S"] = "7200"
project = ["./scripts/rayexp", "--project-dir", project_dir]

def run(args):
    cmd = ["conda", "run", "-n", conda_env, "bash", "-lc", " ".join(args)]
    p = subprocess.run(
        cmd,
        cwd=workspace,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    return p.returncode, p.stdout, p.stderr

def metric_from_result(payload, key):
    if key in payload:
        return payload[key]
    for top in ("summary", "evaluation", "metrics", "result", "evaluation_results", "evaluationResults"):
        d = payload.get(top)
        if isinstance(d, dict) and key in d:
            return d[key]
    return None

def build_custom_experiment_file(src_rel: str, short_name: str) -> str:
    src = workspace / project_dir / src_rel
    if not src.exists():
        raise RuntimeError(f"missing source experiment: {src}")
    text = src.read_text()
    env_name = "default_satellite_env_have_sun" if have_sun else "default_satellite_env"
    text = text.replace("environment: default_satellite_env_have_sun", f"environment: {env_name}")
    text = text.replace("environment: default_satellite_env", f"environment: {env_name}")

    # Override episode count robustly.
    text = text.replace("num_episodes: 800", f"num_episodes: {episodes}")
    text = text.replace("num_episodes: 200", f"num_episodes: {episodes}")

    # Keep per-run output under workspace to avoid collisions.
    out_rel = f"./outputs/evaluation_single_blue_{episodes}eps_{'havesun' if have_sun else 'nosun'}_{short_name}"
    for prefix in (
        "./outputs/evaluation_single_blue_800eps_",
        "./outputs/evaluation_single_blue_200eps_havesun_",
        "./outputs/evaluation_single_blue_200eps_",
    ):
        if prefix in text:
            head = text.split(prefix, 1)[0]
            tail = text.split(prefix, 1)[1]
            # replace the whole line in a simple way
            text = text.replace(f"{prefix}{tail.splitlines()[0]}", out_rel)
            break
    if "output_dir:" in text:
        # Final guard: replace line by line.
        lines = []
        for ln in text.splitlines():
            if ln.strip().startswith("output_dir:"):
                indent = ln[: len(ln) - len(ln.lstrip())]
                ln = f"{indent}output_dir: {out_rel}"
            lines.append(ln)
        text = "\n".join(lines) + "\n"

    dst_rel = f"experiments/generated_eval_{episodes}eps_{'havesun' if have_sun else 'nosun'}_{short_name}.yaml"
    dst = workspace / project_dir / dst_rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(text)
    return dst_rel

submitted = []
for policy, base_exp, short_name in base_exp_map:
    exp = build_custom_experiment_file(base_exp, short_name)
    rc, out, err = run(project + ["run", exp, "--json"])
    if rc != 0:
        raise RuntimeError(f"submit failed {policy}: {err[-800:]}")
    data = json.loads(out)
    job_id = data.get("job_id")
    if not job_id:
        raise RuntimeError(f"missing job_id for {policy}")
    submitted.append({"policy": policy, "exp": exp, "job_id": job_id})
    print(f"[submit] {policy}: {job_id}", flush=True)

pending = {x["job_id"]: x for x in submitted}
while pending:
    finished = []
    for jid, item in list(pending.items()):
        rc, out, err = run(project + ["jobs", "status", jid, "--json"])
        if rc != 0:
            continue
        st = json.loads(out).get("status")
        print(f"[status] {item['policy']}: {st}", flush=True)
        if st == "succeeded":
            finished.append(jid)
        elif st in {"failed", "cancelled"}:
            raise RuntimeError(f"job failed {item['policy']} {jid} status={st}")
    for jid in finished:
        pending.pop(jid, None)
    if pending:
        time.sleep(20)

rows = []
for item in submitted:
    policy = item["policy"]
    jid = item["job_id"]
    rc, out, err = run(project + ["jobs", "result", jid, "--json"])
    if rc != 0:
        raise RuntimeError(f"result failed {policy}: {err[-800:]}")
    data = json.loads(out)
    arts = data["result"]["artifact_index"]["artifacts"]

    d = out_root / policy
    d.mkdir(parents=True, exist_ok=True)
    step_path = d / "evaluation_steps.jsonl"
    res_path = d / "evaluation_results.json"
    urllib.request.urlretrieve(arts["stepTracePath"], step_path)
    urllib.request.urlretrieve(arts["evaluationResultsPath"], res_path)

    eps = set()
    lines = 0
    with step_path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            lines += 1
            try:
                j = json.loads(line)
            except Exception:
                continue
            ep = j.get("episode") or j.get("episode_id") or j.get("episodeIndex")
            if ep is not None:
                eps.add(ep)
    if len(eps) != episodes:
        raise RuntimeError(f"episode mismatch {policy}: expected {episodes}, got {len(eps)}")

    r = json.loads(res_path.read_text())
    row = {
        "policy": policy,
        "job_id": jid,
        "unique_episodes": len(eps),
        "lines": lines,
        "win_rate": metric_from_result(r, "win_rate"),
        "success_rate": metric_from_result(r, "success_rate"),
        "mean_reward": metric_from_result(r, "mean_reward") or metric_from_result(r, "episode_reward_mean"),
        "mean_episode_length": metric_from_result(r, "mean_episode_length") or metric_from_result(r, "episode_len_mean"),
    }
    rows.append(row)
    print(f"[download] {policy}: episodes={len(eps)}", flush=True)

manifest_name = f"run_manifest_{episodes}eps_{'havesun' if have_sun else 'nosun'}.json"
(out_root / manifest_name).write_text(
    json.dumps(
        {
            "suite": f"{episodes}eps_{'havesun' if have_sun else 'nosun'}",
            "have_sun": have_sun,
            "episodes_per_policy": episodes,
            "rows": rows,
        },
        ensure_ascii=False,
        indent=2,
    )
)

title = f"## 策略{episodes}_{'havesun' if have_sun else 'nosun'}（{'开启太阳条件' if have_sun else '默认条件'}）"
md = [
    title,
    "",
    f"本目录包含 6 个策略，每个策略 {episodes} episodes。",
    "",
    "| policy | job id | 胜率 | 成功率 | 平均回合奖励 | 平均回合长度 |",
    "| --- | --- | ---: | ---: | ---: | ---: |",
]
for x in rows:
    wr = float(x["win_rate"] if x["win_rate"] is not None else 0.0)
    sr = float(x["success_rate"] if x["success_rate"] is not None else 0.0)
    mr = float(x["mean_reward"] if x["mean_reward"] is not None else 0.0)
    ml = float(x["mean_episode_length"] if x["mean_episode_length"] is not None else 0.0)
    md.append(
        f"| `{x['policy']}` | `{x['job_id']}` | {wr:.4f} | {sr:.4f} | {mr:.4f} | {ml:.4f} |"
    )
(out_root / "README.md").write_text("\n".join(md) + "\n")

print("[done] all policies completed and archived", flush=True)
PY

echo "[3/6] Validating output folder structure"
ls -R "$OUTPUT_DIR" >/dev/null

echo "[4/6] Done"
echo "Episodes:     $EPISODES"
echo "Have sun:     $HAVE_SUN"
echo "Output dir:   $OUTPUT_DIR"
echo "Project dir:  $PROJECT_DIR"
echo "Conda env:    $CONDA_ENV"
echo "Temp ws:      $TEMP_WORKSPACE"
