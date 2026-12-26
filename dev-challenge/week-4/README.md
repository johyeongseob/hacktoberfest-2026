# Exorcising the Training Table

Hacktoberfest 2026 DEV Challenge, Week 4 (theme: Ghost in the Machine).

The post compares three models: before fine-tuning, fine-tuned without a box,
and fine-tuned with the ground-truth box.

DEV post: [My Picnic Robot Was Haunted by Its Training Table. A Green Box Showed It the Way](https://dev.to/johyeongseob/my-picnic-robot-is-haunted-by-the-table-it-trained-on-5ej0)

<p align="center">
  <img src="assets/scene3_creamcheese_then_ketchup_three_conditions.webp" alt="Three robots given the same request, cream cheese and then ketchup: before fine-tuning, fine-tuned without a box, and fine-tuned with a green box around the asked item">
</p>

*The same request, "cream cheese, then ketchup". Left to right: before
fine-tuning, fine-tuned without a box, and fine-tuned with the box. None of
them trained on this table layout or this item order.*

<p align="center">
  <img src="assets/three_conditions_success.png" alt="Success rates of the three models on the single-pick and two-item tests">
</p>

## Idea

Week 3 found a ghost in `lerobot/smolvla_libero`: asked for any item on a
LIBERO-Object table, it picks the item that table was trained on. Scripted
demos of every item broke that habit but did not teach the model to read the
item name. Week 4 asks whether marking the asked item on the camera image
does what the scripted demos alone did not. The box here comes from the
simulator, a perfect detector; a learned detector was not tested with the
robot.

1. **Reproduce** with a new training set and a test that holds out table
   layouts and item orders.
2. **Add the box**: the same data with the asked item boxed from the
   simulator, the same test.

Every command below runs from `dev-challenge/week-4` on the pod, set up as
in [setup.md](setup.md), with the environment active.

| Folder | What |
| --- | --- |
| [`data`](data) | The plan: which chains are trained and which are tested |
| [`datagen`](datagen) | Scripted demos, the box, and the recorders |
| [`train`](train) | Training-set builder and normalization statistics |
| [`eval`](eval) | The 180-episode test |
| [`results`](results) | Test results without videos, and training loss |
| [`tools`](tools) | Chart script |
| [`assets`](assets) | Figures and the demo clip of the post |

## Training set: 310 episodes

| Part | Episodes |
| --- | --- |
| Original LIBERO-Object demos, one per scene | 10 |
| Single picks: every item of every scene once (10 scenes x 6 items) | 60 |
| Two-item chains: 24 of the 30 ordered pairs per scene | 240 |

### 1. The plan

```
python data/make_chain_plan.py
```

Per scene, with its six items A to F in `SCENE_ITEMS` order: `train` holds
the six single items and the 24 pairs outside the cycle A->B, B->C, ...,
F->A; `test` holds that cycle (held-out orders); `test_seen` holds the
reverse cycle B->A, ..., A->F (trained orders, tested as a control).
The result is [`data/pair_plan.json`](data/pair_plan.json).

### 2. Record the 300 scripted chains

```
bash datagen/run_record_all.sh
```

[`datagen/scripted_pick.py`](datagen/scripted_pick.py) reads the object
positions from the simulator, moves the gripper over the asked item, grasps
it, and places it in the basket, at about the human LIBERO-Object pace.
[`datagen/record_scripted.py`](datagen/record_scripted.py) stores every step
as LeRobot data (both cameras, arm state, action, the sentence of the item
being picked). Chains start from training initial states 10 to 49 (0 to 9
are for the test); only chains with every item in the basket are kept, and
a failed chain is retried from the next state, up to 40 states.

All 300 recorded, in about 35 minutes on 16 CPUs (14 recorders in
parallel, 3 per scene), into `/workspace/outputs/week4/pairs30`.

Tall bottles (ketchup, salad dressing) are carried 0.30 m over the basket.
At 0.35 m the elbow straightens to its joint limit, and 13 chains of this
plan (a tall bottle first in scenes 3, 8 and 9) failed from every state.

### 3. Merge with the original demos, keep smolvla_libero's normalization

```
python train/prepare_data.py --chains /workspace/outputs/week4/pairs30/scripted-chains \
  --out /workspace/outputs/week4/train-data/pairs30
python train/use_base_stats.py /workspace/outputs/week4/train-data/pairs30
```

Result: 310 episodes, 10 instructions (one per item).

### Samples

Two scripted episodes made the same way, from training initial state 10
([`samples`](samples)):

| Video | Chain |
| --- | --- |
| [`task3_saladdressing_init10.mp4`](samples/task3_saladdressing_init10.mp4) | Scene 3: salad dressing (8 s) |
| [`task9_ketchup-saladdressing_init10.mp4`](samples/task9_ketchup-saladdressing_init10.mp4) | Scene 9: ketchup, then salad dressing (14.5 s) |

```
S=/workspace/outputs/week4/samples
python datagen/scripted_pick.py --task-id 3 --items "salad dressing" --per-item --init-state 10 --output-dir $S
python datagen/scripted_pick.py --task-id 9 --items ketchup "salad dressing" --per-item --init-state 10 --output-dir $S
```

## Test: 180 episodes

Every episode starts from initial state 0, which no training episode uses,
with up to 300 steps per item.

| Test | Episodes | Command |
| --- | --- | --- |
| Every item in every scene | 60 | `bash eval/run_cross_items.sh` |
| Two items, trained orders | 60 | `SPLIT=test_seen bash eval/run_chain_eval.sh` |
| Two items, held-out orders | 60 | `SPLIT=test bash eval/run_chain_eval.sh` |

The first item of every two-item episode is one more single pick, so the
test has 180 single-pick records in all.

Before fine-tuning (`smolvla_libero` as published):

```
E=/workspace/outputs/week4/eval/base
OUT=$E/single bash eval/run_cross_items.sh
SPLIT=test_seen VIDEO=1 OUT=$E/seen bash eval/run_chain_eval.sh
SPLIT=test VIDEO=1 OUT=$E/heldout bash eval/run_chain_eval.sh
```

## Results

### 1. Before fine-tuning (smolvla_libero as published)

[`results/before-fine-tuning`](results/before-fine-tuning): `single.jsonl`,
`trained.jsonl` (trained orders) and `heldout.jsonl` (held-out orders), one
line per episode, scenes 0 to 9 in order.

| Test | Result |
| --- | --- |
| Scene's own item | 10/10 |
| Any other item | 0/50: 27 lifted another item (23 of them the scene's own item), 23 lifted nothing |
| Two items, trained orders | 0/60; first item in 10, 17 of 120 items in the basket |
| Two items, held-out orders | 0/60; first item in 10, 13 of 120 items in the basket |

The Week 3 shortcut holds on a layout no run has trained on: Week 3
measured the same on another layout (10/10, 1/50, 24 of 26 wrong lifts).
For this model the trained and held-out orders are the same test, since it
never saw any of them.

### 2. Fine-tuned without the box

`smolvla_libero` fine-tuned on the training set above with Week 3's recipe
(whole model, vision encoder frozen, batch 32, lr 2.5e-5, 9,000 steps,
checkpoints at 3,000, 6,000 and 9,000; about 75 minutes on one A100), then
tested at step 9,000 with `POLICY=<run>/checkpoints/009000/pretrained_model`.
Results: [`results/fine-tuned`](results/fine-tuned).

| Test | Before fine-tuning | Fine-tuned |
| --- | --- | --- |
| Scene's own item | 10/10 | 2/10 |
| Any other item | 0/50 | 3/50 |
| Wrong lifts that were the scene's own item | 23 of 27 | 10 of 28 |
| Lifted nothing (other items) | 23 | 18 |
| Trained orders: first item in | 10/60 | 6/60 |
| Trained orders: both items in | 0/60 | 1/60 |
| Held-out orders: first item in | 10/60 | 6/60 |
| Held-out orders: both items in | 0/60 | 1/60 |

The shortcut is broken: a wrong pick is now the scene's own item about a
third of the time (one in five if the five other items were picked at
random), not 85%. But the asked item reaches the basket only 3 times in 50
(the other 47: 28 wrong lifts, 18 lifted nothing, 1 lifted the asked item
but missed the basket), and the scene's own item drops from 10/10 to 2/10.
Trained and held-out orders score the same, so no order was memorized;
picking the right item is the bottleneck. The two two-item successes:
scene 7, cream cheese then chocolate pudding (trained), and scene 3, ketchup
then salad dressing (held out). One model call takes 0.47 s on average.

### 3. Fine-tuned with the ground-truth box

The same 310 episodes, recorded again with the asked item boxed in green on
both cameras ([`datagen/mark.py`](datagen/mark.py): the bounding box of the
item's geoms in the simulator, projected into each camera). Once an item is
in the basket, the box moves to the next one. The ten human demos are
re-rendered with the box from the original LIBERO files
([`datagen/record_originals.py`](datagen/record_originals.py)), since
lerobot/libero keeps only their videos.

```
MARK=1 OUT=/workspace/outputs/week4/pairs30-mark bash datagen/run_record_all.sh
python datagen/record_originals.py --root /workspace/outputs/week4/originals-mark
python train/prepare_data.py --chains /workspace/outputs/week4/pairs30-mark/scripted-chains \
  --originals /workspace/outputs/week4/originals-mark --out /workspace/outputs/week4/train-data/pairs30-mark
python train/use_base_stats.py /workspace/outputs/week4/train-data/pairs30-mark
```

Fine-tuned with the same recipe as the run without the box, then tested
with the box drawn before every model call:

```
P=/workspace/outputs/week4/train/pairs30-mark/checkpoints/009000/pretrained_model
E=/workspace/outputs/week4/eval/pairs30-mark-gt-009000
POLICY=$P MARK=gt OUT=$E/single bash eval/run_cross_items.sh
POLICY=$P MARK=gt SPLIT=test_seen VIDEO=1 OUT=$E/seen bash eval/run_chain_eval.sh
POLICY=$P MARK=gt SPLIT=test VIDEO=1 OUT=$E/heldout bash eval/run_chain_eval.sh
```

Results: [`results/gt-box-009000`](results/gt-box-009000).

| Test (step 9,000) | Before fine-tuning | No box | Ground-truth box |
| --- | --- | --- | --- |
| Scene's own item | 10/10 | 2/10 | 8/10 |
| Any other item | 0/50 | 3/50 | 37/50 |
| Wrong lifts that were the scene's own item | 23 of 27 | 10 of 28 | 0 of 1 |
| Lifted nothing (other items) | 23 | 18 | 6 |
| Trained orders: first item in | 10/60 | 6/60 | 47/60 |
| Trained orders: both items in | 0/60 | 1/60 | 21/60 |
| Held-out orders: first item in | 10/60 | 6/60 | 47/60 |
| Held-out orders: both items in | 0/60 | 1/60 | 24/60 |

With the box, the table no longer decides: other items are picked almost as
often as the scene's own, and a wrong lift almost never happens. Trained and
held-out orders score about the same (21/60 vs 24/60), so the robot follows
the box rather than a memorized order. The second item is the weak step:
about half the chains that get the first item in fail on the second. One
model call takes 0.43 s on average.

The chart in the post (runs anywhere with matplotlib, from the result files):

```
python tools/plot_three_conditions.py results/before-fine-tuning results/fine-tuned results/gt-box-009000 \
  --labels "Before fine-tuning" "Fine-tuned, no box (9k)" "Fine-tuned, ground-truth box (9k)" \
  --out assets/three_conditions_success.png
```

Training loss of both runs: [`results/train-loss`](results/train-loss).

## Limits

The box here comes from the simulator, so it is always right. A real robot
would need a detector: of five frozen ones checked on the test layout, the
best, OWLv2, found the asked item in 35 of 120 questions
([`results/detectors`](results/detectors)).
