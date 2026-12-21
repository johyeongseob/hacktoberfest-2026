# Packing the Picnic From One Lazy Sentence

Hacktoberfest 2026 DEV Challenge, Week 3 (theme: Slow and Steady).

DEV post: [My Picnic Robot Memorized the Table, Not My Words](https://dev.to/johyeongseob/my-picnic-robot-memorized-the-table-not-my-words-1dd5)

<p align="center">
  <img src="assets/two_items_creamcheese_then_dressing.webp" alt="SmolVLA puts the cream cheese and then the salad dressing in the basket">
</p>

*"Grab the cream cheese and the salad dressing." This is the one success in
80 two-item episodes.*

## Idea

Weeks 1 and 2 asked `lerobot/smolvla_libero` for one picnic item at a time.
Week 3 asks for two in one sentence. The request is split into one step per
item, SmolVLA carries out each step, and the instruction moves on once the
simulator reports that the item is in the basket.

## Results

**The model packs the table, not the sentence.** Each LIBERO-Object scene has
six items, but the model was trained to pick only one of them.

| Asked for | Published | Fine-tuned on scripted demos (3k to 9k steps) |
| --- | --- | --- |
| The scene's own item | 10/10 | 3 to 5 of 10 |
| Any other item | 1/50 | 3 to 5 of 50 |
| Wrong lifts that were the scene's own item | 24 of 26 | 12 of 40 (3k), 16 of 41 (6k) |

<p align="center">
  <img src="assets/cross_items_before_after.png" alt="Every item in every scene, before and after fine-tuning">
</p>

*Left: published. Middle: fine-tuned on the first scripted demos, which had
hidden pauses. Right: fine-tuned on the steady demos, the model in the table
(9k steps).*

**Breaking the habit did not teach the item names.** A script wrote demos of
every item from the simulator's object positions. After fine-tuning on them,
wrong picks mostly stopped going to the scene's own item, but they did not go
to the asked item either.

**Two items in order: 1/80** (first item in: 15/80) with the final model.
At about 10% per item, two in a row is about 1%.

Limits: simulation only, one training run per setting, and one or two
training layouts per scene (states 46 and 47), not the test states.

## Folders

| Folder | What |
| --- | --- |
| [`data`](data) | Which item orders are trained and which are held out |
| [`datagen`](datagen) | Scripted demos and the recorder |
| [`train`](train) | Training set builder and training script |
| [`eval`](eval) | Request splitter, step-by-step rollout, every item in every scene |
| [`tools`](tools) | Chart script and the comparison with human demos |
| [`results`](results) | Side experiment: [normalization statistics](results/stats-ablation/README.md) |

## Run it

Set up the pod as in [setup.md](setup.md), then from `dev-challenge/week-3`:

```
python eval/split_request.py "grab the butter and the ketchup"
DEVICE=cuda PARALLEL=10 INIT=46 VENV=/workspace/venvs/hf26-week3/bin/activate OUT=/workspace/outputs/week3/cross-items bash eval/run_cross_items.sh
```

The scripted data set and the fine-tuned models of this week were not kept.
[Week 4](../week-4) records a cleaner set with the same controller, which is
[on the Hugging Face Hub](https://huggingface.co/datasets/johyeongseob/libero-object-picnic-pairs).

## Next

[Week 4](../week-4) marks the asked item with a green box on the camera images.
