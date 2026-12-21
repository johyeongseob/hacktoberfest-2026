"""Build the training set: the 300 scripted chains plus one original demo per item.

The scripted chains teach new behavior (other items, the next item after
one is in the basket). Fine-tuning on them alone could make the robot
forget its original single-item demos, so the first LIBERO-Object demo of
each of the ten items from lerobot/libero (pinned revision) is copied in as
well. The copies are written with the same features as the scripted
recordings, then everything is merged into one LeRobot dataset. The merged
folder also gets episodes.jsonl (where every episode came from) and, for
chains recorded with --save-states, sim_states/episode_<N>.npy.

Usage (on the pod, from dev-challenge/week-4):
    python train/prepare_data.py --chains /workspace/outputs/week4/pairs30/scripted-chains \
        --out /workspace/outputs/week4/train-data/pairs30
"""

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import snapshot_download
from lerobot.datasets.aggregate import aggregate_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datagen"))
from record_scripted import FEATURES, FPS  # noqa: E402

REPO_ID = "lerobot/libero"
REVISION = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"  # pinned revision (as in Weeks 2 and 3)
OBJECT_SENTENCE = "pick up the {} and place it in the basket"
ITEMS = [
    "alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
    "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice",
]


def demos_per_item(count: int) -> dict[str, list[int]]:
    # Episode indices of the first `count` LIBERO-Object demos of each item,
    # found as in week-2/data/make_subsets.py: task of each episode from the
    # small data parquet files (no videos).
    root = Path(snapshot_download(
        REPO_ID, repo_type="dataset", revision=REVISION,
        allow_patterns=["meta/tasks.parquet", "data/*/*.parquet"],
    ))
    tasks = {r["task_index"]: r["__index_level_0__"] for r in pq.read_table(root / "meta/tasks.parquet").to_pylist()}
    episodes = {item: set() for item in ITEMS}
    for path in sorted(root.glob("data/*/*.parquet")):
        table = pq.read_table(path, columns=["episode_index", "task_index"])
        for episode, task in zip(table.column("episode_index").to_pylist(), table.column("task_index").to_pylist()):
            for item in ITEMS:
                if tasks[task] == OBJECT_SENTENCE.format(item):
                    episodes[item].add(episode)
    missing = [item for item, found in episodes.items() if not found]
    if missing:
        raise SystemExit(f"No LIBERO-Object demo found for {missing}")
    return {item: sorted(found)[:count] for item, found in episodes.items()}


def to_uint8_hwc(image) -> np.ndarray:
    return (image.permute(1, 2, 0).clamp(0, 1).numpy() * 255).round().astype(np.uint8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--chains", type=Path, nargs="+", required=True, help="Merged scripted chain data sets")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--originals", type=Path, default=None,
        help="Human demos already recorded (datagen/record_originals.py, with the box) instead of lerobot/libero's",
    )
    args = parser.parse_args()

    if args.originals is not None:
        merge([*args.chains, args.originals], args.out)
        return
    chosen = demos_per_item(1)
    print("original demos per item:", {item: len(found) for item, found in chosen.items()})
    source = LeRobotDataset(REPO_ID, revision=REVISION, episodes=sorted(e for found in chosen.values() for e in found))
    originals_root = args.out.parent / f"{args.out.name}-originals"
    if originals_root.exists():
        shutil.rmtree(originals_root)
    originals = LeRobotDataset.create(
        repo_id=f"local/{originals_root.name}", fps=FPS, features=FEATURES, root=originals_root, robot_type="panda"
    )
    current = None
    for i in range(len(source)):
        frame = source[i]
        episode = int(frame["episode_index"])
        if current is not None and episode != current:
            originals.save_episode()
        current = episode
        originals.add_frame({
            "observation.images.image": to_uint8_hwc(frame["observation.images.image"]),
            "observation.images.image2": to_uint8_hwc(frame["observation.images.image2"]),
            "observation.state": frame["observation.state"].numpy().astype(np.float32),
            "action": frame["action"].numpy().astype(np.float32),
            "task": frame["task"],
        })
    originals.save_episode()
    originals.finalize()
    # Where each copied demo came from (the copies keep the source's order).
    item_of = {e: item for item, found in chosen.items() for e in found}
    (originals_root / "episodes.jsonl").write_text("".join(
        json.dumps({"episode": i, "source": f"{REPO_ID}@{REVISION[:7]}", "source_episode": e, "items": [item_of[e]]}) + "\n"
        for i, e in enumerate(sorted(item_of))
    ))
    merge([*args.chains, originals_root], args.out)


def episode_lengths(root: Path) -> Counter:
    lengths = Counter()
    for path in (root / "data").rglob("*.parquet"):
        lengths.update(pq.read_table(path, columns=["episode_index"]).column("episode_index").to_pylist())
    return lengths


def merge(roots: list[Path], out: Path) -> None:
    aggregate_datasets(
        repo_ids=[f"local/{root.name}" for root in roots], roots=roots,
        aggr_repo_id=f"local/{out.name}", aggr_root=out,
    )
    merged = LeRobotDataset(f"local/{out.name}", root=out)
    print(f"{out}: {merged.num_episodes} episodes, {merged.num_frames} frames, {len(merged.meta.tasks)} tasks")

    # Carry episodes.jsonl and sim_states/ (if a root has them) over to the
    # merged numbering: the roots are merged in order.
    merged_lengths = episode_lengths(out)
    offset = 0
    episodes = []
    for root in roots:
        lengths = episode_lengths(root)
        info = root / "episodes.jsonl"
        entries = [json.loads(line) for line in open(info)] if info.exists() else []
        for e in entries:
            index = offset + e["episode"]
            assert merged_lengths[index] == lengths[e["episode"]], f"{root.name} episode {e['episode']} moved"
            states = root / "sim_states" / f"episode_{e['episode']:06d}.npy"
            if states.exists():
                (out / "sim_states").mkdir(exist_ok=True)
                shutil.copy(states, out / "sim_states" / f"episode_{index:06d}.npy")
            episodes.append({**e, "episode": index})
        offset += len(lengths)
    if episodes:
        (out / "episodes.jsonl").write_text("".join(json.dumps(e) + "\n" for e in episodes))
        print(f"wrote {out / 'episodes.jsonl'} ({len(episodes)} episodes)")


if __name__ == "__main__":
    main()
