# Beyond the Challenge: A Learned Pointer for the Picnic Robot

Follow-up to Week 4 of the Hacktoberfest 2026 DEV Challenge.

Status: in progress. The data set is rebuilt and on the Hugging Face Hub:
[johyeongseob/libero-object-picnic-pairs](https://huggingface.co/datasets/johyeongseob/libero-object-picnic-pairs).

## Goal

Week 4 showed that `lerobot/smolvla_libero` follows a green box drawn around
the asked item: with the box, other items go from 3/50 to 37/50, and two
items in order from 1/60 to 24/60. But that box came from the simulator, a
perfect pointer. Here a learned detector draws the box instead, on the same
training set and the same 180-episode test, and an agent runs the two-item
requests.

- **Same data, same test.** The 310 training episodes and the 180 test
  episodes of [Week 4](../week-4), so every result compares directly. The
  no-box and exact-box robots were trained and tested in Week 4, so their
  numbers are the baselines; only the detector-box robot is new.
- **One pipeline, a swappable marker.** Record once with the simulator
  state of every frame; the step that draws on the images (no mark, exact
  box, detector box, later a mask) is the only part that changes.
- **The exact box is the answer key.** It trains and scores the detector;
  the robot never sees it in the final runs.
- **Upload before the pod goes.** The data set goes to the Hub before any
  training, and the final models before the pod is deleted.

## Milestones

Each milestone ends with a check and has a fallback, so a weak result
still leaves a finished step.

### 1. Rebuild the data set and save it

Re-record the Week 4 training set on a new pod, now with the simulator
state of every frame (`STATES=1`) and `episodes.jsonl` (the items and
initial state of every episode), using the Week 4 recorder.

- Done when: 310 episodes, with states and `episodes.jsonl` aligned (the
  merge checks episode lengths); the episodes match Week 4 (same chain plan
  `data/pair_plan.json`, same seed, same items and order per scene; the
  Week 4 data set itself is gone, so frames cannot be compared one by one);
  the three recorder changes in `week-4` are committed; the data set is on
  the Hub (private first).
- Fallback: if a scene fails to record, keep the Week 4 retry rule and note
  the missing chains. If the episodes differ from Week 4, say so next to
  every comparison with the Week 4 numbers.

### 2. A pipeline with a swappable marker

One marker interface used both to render training images from the saved
states and at test time before every model call:
`marker(frame, asked item) -> marked camera images`.

- Move first: `detect.py` and `check_detector.py` from Week 4 (`datagen/`
  and `eval/`) to this folder. They belong here, but Week 4's
  `eval/chain_rollout.py` imports `detect.py`, so remove its
  `--mark detector` option at the same time and rerun one Week 4 episode
  with `--mark none` and one with `--mark gt` to check it.
- Markers: none, exact box (Week 4 `datagen/mark.py`), detector box; a mask
  later.
- Done when: re-rendering with the exact box reproduces the Week 4 boxed
  images, and a short test run with each marker works end to end.
- Fallback: instead of a new pipeline, copy Week 4's `eval/chain_rollout.py`
  here with its `--mark none|gt|detector` option and add the detector box to
  it only.

### 3. A detector that finds the asked item

Frozen detectors miss most items: in the Week 4 check
([`results/frozen-detectors`](results/frozen-detectors)), the best, OWLv2, put
its top box on the asked item in 35 of 120 questions (10 scenes x 6 items
x 2 cameras) on the test layout. So a detector is fine-tuned, with the
exact boxes from the saved states as labels, on the training layouts only.

- Which detector: not decided yet. Candidates are the five frozen ones of
  the Week 4 check (OWLv2, YOLO-World, Florence-2, OWL-ViT, Grounding DINO)
  and others. To weigh: hits before and after fine-tuning, milliseconds
  per detection, how easy it is to fine-tune, and whether it can give a
  mask later (milestone 6). Chosen before fine-tuning starts.
- Measure on the test layout: hits (IoU >= 0.5) over the 120 questions, per
  camera and per item, and milliseconds per detection (the robot waits for
  it on every model call).
- Done when: the fine-tuned detector clearly beats 35/120 and fits the
  robot's control loop.
- Fallback: a detector fine-tuned on one camera only, or a frozen detector
  with the scene's item list as the only allowed answers.

### 4. The robot with the detector's box

Fine-tune `smolvla_libero` with Week 4's recipe and test it on the
180 episodes, boxes drawn by the detector at test time. This is the only
robot trained here.

- Baselines, not retrained: the Week 4 numbers for no box (3/50 other
  items, 1/60 unseen orders) and the exact box (37/50, 24/60). The Week 4
  checkpoints were not kept, so these are numbers only, not models to run
  again.
- Compare: the detector box against both baselines, and the gap to the
  exact box. Which training images to use (exact boxes or detector boxes)
  is decided after milestone 3.
- Done when: the 180-episode results and the inference time per call,
  detector included.
- Fallback: if the detector is too weak, train on exact boxes and test
  with detector boxes, and report how far the result falls.

### 5. An agent for two-item requests

In Week 4 the simulator switched the request to the second item once the
first was in the basket, and the second item failed about half the time.
Here an agent runs the request instead. To be designed together before it
starts; questions to settle:

- What the agent sees (camera images, the detector's boxes, the robot's
  progress) and what it decides (which item next, when an item is done,
  when to retry).
- How a request is given: one sentence for both items ("put the cream
  cheese and the ketchup in the basket") or two.
- The test: the same 120 two-item episodes, with the agent in place of the
  simulator's switch.
- Fallback: a fixed plan (split the sentence, watch the basket with the
  detector, retry once).

### 6. Masks instead of boxes (optional)

The same pipeline with a mask marker: exact masks from the simulator first,
then a learned one. Only if milestones 1 to 4 are done.

### 7. Publish

- Data set: public, with a card (what it is, the saved states, how to
  re-render with any marker).
- Models: the final robot model and the fine-tuned detector only, each
  with a card that says which images it expects.
- This README with the results, and a post if the results are worth one.
