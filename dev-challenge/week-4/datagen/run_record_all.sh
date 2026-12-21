#!/usr/bin/env bash
# Record the training chains of data/pair_plan.json for all ten scenes in
# parallel (PARTS datasets per scene), then merge them into one LeRobot dataset.
#   bash datagen/run_record_all.sh
# With the asked item boxed on both cameras (datagen/mark.py):
#   MARK=1 OUT=/workspace/outputs/week4/pairs30-mark bash datagen/run_record_all.sh
# With the simulator state of every frame (for rendering the frames again later):
#   STATES=1 bash datagen/run_record_all.sh
# Writes OUT/scene<N>-part<i> (with chains.jsonl and a log) and OUT/scripted-chains (merged,
# with episodes.jsonl: the chain and initial state of every episode, and sim_states/ if saved).

# Run from dev-challenge/week-4 so the relative paths below work.
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# The environment also sets LIBERO_CONFIG_PATH and MUJOCO_GL.
source "${VENV:-/workspace/venvs/hf26-week3/bin/activate}"
set -euo pipefail

SCENES=${SCENES:-"0 1 2 3 4 5 6 7 8 9"}
PARALLEL=${PARALLEL:-14}
MAX_TRIES=${MAX_TRIES:-40}
PARTS=${PARTS:-3}
PLAN=${PLAN:-data/pair_plan.json}
OUT=${OUT:-/workspace/outputs/week4/pairs30}
MARK=${MARK:-0}
STATES=${STATES:-0}  # 1: also save the simulator state of every frame

mkdir -p "$OUT"
for scene in $SCENES; do
  for ((part = 0; part < PARTS; part++)); do
    while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do wait -n; done
    name="scene$scene-part$part"
    echo "$name"
    python datagen/record_scripted.py --task-id "$scene" --plan "$PLAN" \
      --part "$part/$PARTS" --max-tries "$MAX_TRIES" $([ "$MARK" = 1 ] && echo --mark) \
      $([ "$STATES" = 1 ] && echo --save-states) \
      --root "$OUT/$name" > "$OUT/$name.log" 2>&1 &
  done
done
wait
grep -h "^saved" "$OUT"/scene*.log

python - "$OUT" <<'EOF'
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from lerobot.datasets.aggregate import aggregate_datasets

out = Path(sys.argv[1])
# Parts that saved no episode have no data to merge.
roots = sorted(p for p in out.glob("scene*-part*") if (p / "data").exists())
merged = out / "scripted-chains"
aggregate_datasets(
    repo_ids=[f"local/{root.name}" for root in roots],
    roots=roots,
    aggr_repo_id="local/scripted-chains",
    aggr_root=merged,
)
print(f"merged {len(roots)} parts into {merged}")

# The parts are merged in order, so episode N of a part becomes episode
# (episodes of the earlier parts) + N. Carry the chain of every episode, and
# its simulator states if they were saved, over to the merged numbering.
lengths = Counter()
for path in (merged / "data").rglob("*.parquet"):
    lengths.update(pq.read_table(path, columns=["episode_index"]).column("episode_index").to_pylist())
offset = 0
episodes = []
for root in roots:
    entries = [json.loads(line) for line in open(root / "chains.jsonl")]
    entries = sorted((e for e in entries if e["success"]), key=lambda e: e["episode"])
    for e in entries:
        index = offset + e["episode"]
        assert lengths[index] == e["frames"], f"{root.name} episode {e['episode']} is not merged episode {index}"
        states = root / "sim_states" / f"episode_{e['episode']:06d}.npy"
        if states.exists():
            (merged / "sim_states").mkdir(exist_ok=True)
            shutil.copy(states, merged / "sim_states" / f"episode_{index:06d}.npy")
        episodes.append({"episode": index, "task_id": e["task_id"], "items": e["items"],
                         "init_state": e["init_state"], "frames": e["frames"]})
    offset += len(entries)
(merged / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
print(f"{len(episodes)} episodes, {sum(lengths.values())} frames; wrote {merged / 'episodes.jsonl'}")
EOF
