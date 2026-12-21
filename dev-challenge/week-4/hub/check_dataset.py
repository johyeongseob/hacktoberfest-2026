"""Check the scripted data set before it is uploaded.

1. The episodes are the training chains of data/pair_plan.json, from training
   initial states only, and every frame has a simulator state.
2. The saved states are usable: for one two-item episode per scene, frames
   are rendered again from the states and compared with the stored video.

Usage (on the pod, from dev-challenge/week-4):
    python hub/check_dataset.py /workspace/outputs/week4/pairs30/scripted-chains --out /workspace/outputs/week4/check
"""

import argparse
import json
import os
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datagen"))
from mark import mark  # noqa: E402
from scripted_pick import item_of, object_name  # noqa: E402

VIEWS = {"observation.images.image": "agentview_image", "observation.images.image2": "robot0_eye_in_hand_image"}
MAX_DIFF = 6.0  # mean absolute difference (0 to 255) that video compression may cause


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="Folder for the picture")
    args = parser.parse_args()

    episodes = sorted((json.loads(line) for line in open(args.root / "episodes.jsonl")), key=lambda e: e["episode"])
    plan = json.loads((Path(__file__).parents[1] / "data/pair_plan.json").read_text())["scenes"]
    for scene, chains in plan.items():
        recorded = sorted(e["items"] for e in episodes if e["task_id"] == int(scene))
        assert recorded == sorted(chains["train"]), f"scene {scene} does not hold the planned chains"
    assert all(10 <= e["init_state"] <= 49 for e in episodes), "an episode starts from a test state"
    assert [e["episode"] for e in episodes] == list(range(len(episodes)))
    dataset = LeRobotDataset("local/check", root=args.root)
    assert dataset.num_episodes == len(episodes) and dataset.num_frames == sum(e["frames"] for e in episodes)
    print(f"plan ok: {len(episodes)} episodes, {dataset.num_frames} frames, all chains as planned", flush=True)

    starts = np.cumsum([0] + [e["frames"] for e in episodes])
    suite = benchmark.get_benchmark_dict()["libero_object"]()
    rows, worst = [], 0.0
    for scene in range(10):
        episode = next(e for e in episodes if e["task_id"] == scene and len(e["items"]) == 2)
        states = np.load(args.root / "sim_states" / f"episode_{episode['episode']:06d}.npy")
        assert len(states) == episode["frames"]
        task = suite.get_task(scene)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=256, camera_widths=256)
        env.seed(0)
        env.reset()
        row, diffs = [], []
        for part in (0.0, 0.3, 0.6, 0.9):
            t = int(part * (len(states) - 1))
            frame = dataset[int(starts[episode["episode"]]) + t]
            assert int(frame["episode_index"]) == episode["episode"] and int(frame["frame_index"]) == t
            obs = env.set_init_state(states[t])
            for key, view in VIEWS.items():
                stored = (frame[key].permute(1, 2, 0).clamp(0, 1).numpy() * 255).astype(np.uint8)
                diffs.append(np.abs(stored.astype(int) - obs[view][::-1, ::-1].astype(int)).mean())
            boxed = mark(env.env.sim, obs, object_name(item_of(frame["task"])))
            row.append(boxed["agentview_image"][::-1, ::-1])
        env.close()
        rows.append(np.concatenate(row, axis=1))
        worst = max(worst, max(diffs))
        print(f"scene {scene} {' -> '.join(episode['items'])}: mean difference {np.mean(diffs):.2f}, "
              f"largest {max(diffs):.2f}", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(args.out / "rendered_from_states.jpg", np.concatenate(rows))
    assert worst < MAX_DIFF, f"a frame rendered from the states differs from the video by {worst:.1f}"
    print("CHECK_OK")


if __name__ == "__main__":
    main()
