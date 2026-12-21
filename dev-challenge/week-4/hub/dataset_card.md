---
license: apache-2.0
task_categories:
- robotics
tags:
- lerobot
- libero
- robotics
- vision-language-action
configs:
- config_name: default
  data_files: data/*/*.parquet
---

# LIBERO-Object picnic pairs (300 episodes)

Scripted demos for asking a robot for any item on a LIBERO-Object table, one
item at a time: 300 episodes, {FRAMES} frames. LIBERO-Object trains one item
per scene, so a model can learn the table instead of the sentence; here every
item of every scene is picked.
Recorded in simulation with a scripted controller (no teleoperation), in the
[LeRobot](https://github.com/huggingface/lerobot) format of
[`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero).

Write-up: [DEV post](https://dev.to/johyeongseob/my-picnic-robot-is-haunted-by-the-table-it-trained-on-5ej0).
Code and results: [GitHub, Week 4](https://github.com/johyeongseob/hacktoberfest-2026/tree/main/dev-challenge/week-4).

## Contents

| Part | Episodes |
| --- | --- |
| Scripted single picks: every item of every scene once (10 scenes x 6 items) | 60 |
| Scripted two-item chains: 24 of the 30 ordered pairs per scene | 240 |

- **Scenes:** the 10 LIBERO-Object tasks (task IDs 0 to 9), six grocery items each.
- **Initial states:** the scripted episodes start from LIBERO initial states
  10 to 49 only; states 0 to 9 are left for testing.
- **Held out:** per scene, with its items A to F, the cycle A->B, B->C, ...,
  F->A is not in the set and serves as a test of unseen orders.
- **Language:** one sentence per step, "pick up the {item} and place it in
  the basket"; in a chain it switches to the next item once the first is in
  the basket.
- **Order of the items:** read it from each frame's `task` or from
  `episodes.jsonl`. The dataset viewer lists an episode's sentences in no
  particular order, so a chain can look reversed there.
- **Features:** `observation.images.image` (agent view) and
  `observation.images.image2` (wrist), 256x256, turned 180 degrees as in
  `lerobot/libero`; `observation.state` (end-effector position, axis-angle,
  two gripper fingers); `action` (7-D OSC_POSE); `task`.
- **Item mark:** none. The images are plain renders.

Extra files next to the LeRobot data:
- `episodes.jsonl`: per episode, the scene, the items in order, and the
  initial state.
- `sim_states/episode_<N>.npy`: the flattened MuJoCo state of every frame
  (the form of the `states` in the LIBERO HDF5 files), so the frames can be
  rendered again, for example with the asked item boxed or outlined.

## The ten human demos used with it

The training set of the write-up has 310 episodes: these 300 and ten human
demos, one per scene, each picking the scene's own item. They are not copied
here, since they are already public in
[`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero)
(revision `a1aaacb`):

| Scene (task ID) | Item | Episode in `lerobot/libero` |
| --- | --- | --- |
{ORIGINALS}

[`train/prepare_data.py`](https://github.com/johyeongseob/hacktoberfest-2026/blob/main/dev-challenge/week-4/train/prepare_data.py)
downloads them and builds the 310-episode set. Their simulator states are in the
[LIBERO HDF5 files](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets).

## How it was made

```
python data/make_chain_plan.py                  # data/pair_plan.json
STATES=1 bash datagen/run_record_all.sh         # these 300 episodes
```

Recorded in December 2026 with the plan and the controller of the October
set of the write-up, which was not kept; that set had no simulator states.

The controller reads the object positions from the simulator, moves over the
asked item, grasps it and places it in the basket at about the human
LIBERO-Object pace. Only episodes with every item in the basket are kept; a
failed chain is retried from the next initial state. Tall bottles (ketchup,
salad dressing) are carried 0.30 m over the basket.

## Result

Fine-tuning `lerobot/smolvla_libero` on the October recording of the
310-episode set (9,000 steps) breaks the table shortcut but does not teach the
item names: on the test at initial state 0, other items go from 0/50 to 3/50.
With the asked item boxed on the images (same episodes), other items reach
37/50. Details in the write-up.

## Limitations

- Simulation only; one demo per item and per ordered pair.
- The scripted motion is not human motion.

## Licenses and sources

This dataset is released under Apache-2.0. It is built from
[LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) scenes and assets
(MIT); please cite LIBERO if you use it.
