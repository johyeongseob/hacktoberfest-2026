<!--
DEV draft source for the Week 4 post. Edit here, then sync to DEV.
Title: My Picnic Robot Was Haunted by Its Training Table. A Green Box Showed It the Way
Tags: devchallenge, hf26challenge, robotics, machinelearning
Series: Hacktoberfest 2026: Exploring Physical AI
-->

*Updated December 2026: added the boxed experiment.*

*This is a submission for the [Hacktoberfest Open-Source AI Challenge Week 4: Ghost in the Machine](https://dev.to/challenges/hacktoberfest-week4-2026-10-26)*

## What I Built

In [Week 3](https://dev.to/johyeongseob/my-picnic-robot-memorized-the-table-not-my-words-1dd5) I found a ghost in my picnic robot. Ask the open robot model [SmolVLA](https://huggingface.co/lerobot/smolvla_libero) for any item on a LIBERO-Object table, and it reaches for the one item that table was trained on, whatever the sentence says. More demos broke that habit but did not teach the robot to read the item name.

This week I started over with one clean setup and three models, all tested the same way:

1. **Before fine-tuning:** the published model, to measure the ghost.
2. **Fine-tuned, no box:** a balanced training set that gives the table nothing to memorize. Does the ghost leave?
3. **Fine-tuned, ground-truth box:** the same training set with a green box drawn around the asked item on the camera images. If the robot cannot read the item name, can it follow a mark?

## Demo

![The same request for three models: cream cheese, then ketchup](https://raw.githubusercontent.com/johyeongseob/hacktoberfest-2026/main/dev-challenge/week-4/assets/scene3_creamcheese_then_ketchup_three_conditions.webp)

One request, "pick up the cream cheese …", then "pick up the ketchup …", on a table layout none of them trained on, in an item order none of them trained on. Before fine-tuning, the robot puts this table's own item (the bbq sauce) in the basket. Fine-tuned without a box, it picks up three different items, none of them the cream cheese. With the box, the cream cheese lands at step 90 and the ketchup at step 191 (20 steps per second).

## One clean setup

All three models are tested on the same 180 episodes, and both fine-tunes train on the same 310 episodes:

| Training set | Episodes |
| --- | --- |
| Single picks: every item of every table once (10 tables × 6 items) | 60 |
| Two-item chains: 24 of the 30 ordered pairs per table | 240 |
| Original LIBERO human demos, one per table | 10 |

- **One demo per task.** [Week 2](https://dev.to/johyeongseob/for-the-price-of-a-coffee-my-picnic-robot-learned-how-i-talk-11n9) found that one demo per item gave most of the gain, and in Week 3, 8 single picks per item plus all 457 original demos still left other items at a few of 50. So the data stays small and balanced, and only the box changes between the two fine-tunes.
- **A test the robot never trained on.** Training uses table layouts 10 to 49; the test uses layout 0. On each table, the six pairs A→B, B→C, …, F→A are left out of training and become the unseen-order test; their reverses (B→A, …), which are in the training set, are the reference.
- **The box.** The simulator knows where every object is, so the asked item gets a green box on both camera images, in training and in the test. Once the first item is in the basket, the box moves to the second. The model itself is unchanged; it only sees a different picture.

The demos are scripted from the simulator's object positions, all at one steady pace, with no teleoperation.

## Results

![Success rates of the three models on the single-pick and two-item tests](https://raw.githubusercontent.com/johyeongseob/hacktoberfest-2026/main/dev-challenge/week-4/assets/three_conditions_success.png)

**Gray: the haunted robot.** Before fine-tuning, it picks the table's own item every time (10/10) and no other item (0/50). Its 17% on the first of two items is the ghost's free points: all 20 of those successes are episodes whose first item happened to be the table's own (20/20; any other first item: 0/100).

![Every item in every scene, before and after fine-tuning without a box](https://raw.githubusercontent.com/johyeongseob/hacktoberfest-2026/main/dev-challenge/week-4/assets/cross_items_before_after.png)

*Before fine-tuning (left), successes sit only on the outlined diagonal, the item each table was trained on. After fine-tuning without a box (right), they leave the diagonal but stay rare and scattered. Rows are tables, columns the item asked for, one episode per cell.*

**Blue: the ghost left, and nothing moved in.** After fine-tuning without a box, a wrong pick is the table's own item in 10 of 28 cases (36%), down from 23 of 27 (85%) and close to picking among the five other items at random (20%). But the robot finds the asked item only 3 times in 50, and two items in order once in 60. Breaking the habit did not teach it to read.

**Orange: the box showed it the way.** With the box, the robot picks other items almost as often as the table's own (74% vs 80%), so the table no longer decides. The first of two items goes in 78% of the time, and both items in order 40% (unseen orders) and 35% (trained orders). Unseen and trained orders score the same (24/60 vs 21/60, and the gap flips sign at 3k and 6k steps), so the robot did not memorize orders. It follows the box.

The drop from 78% to 40% is the next bottleneck: once the first item is in, the second one fails about half the time.

**Limits:** the box comes from the simulator, so this is the robot with a perfect pointer, not with a detector. One training run per setting, one test layout, simulation only.

## Notes from the Bench: a ghost in my own script

Recording the 300 demos, 13 chains failed from every one of the 40 training layouts, all of them asking for a tall bottle first. The arm reached the bottle, carried it, and then grabbed air at the next item.

Logging the joints found it: carrying a tall bottle 0.35 m above the basket straightened the elbow to its joint limit (joint 4 at -4°). With one joint pinned, the controller gave up orientation to keep position, the gripper turned about 17.5°, and the arm could not pull back toward its base. A phantom twist, invisible in the success logs. Carrying tall bottles at 0.30 m fixed all 13, and the tall-bottle demos went from about 300 steps to about 145, the same as the human ones. The Week 3 data had the same quiet slowdown in it.

## How I Built It

| Part | Choice |
| --- | --- |
| Model | [`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero), 450M parameters, LeRobot 0.6.1 |
| Simulation | LIBERO-Object on robosuite and MuJoCo |
| Demos | Scripted pick-and-place from simulator object poses, one pace, failed attempts discarded and retried from the next layout |
| Box | Green box around the asked item, projected from its simulator position onto both camera images; no change to the model |
| Fine-tuning | Whole model (vision encoder frozen), batch 32, lr 2.5e-5, 9,000 steps, about 75 minutes on one A100; same settings with and without the box |
| Test | 180 episodes from an unseen layout: every item in every table (60), two items in unseen (60) and trained (60) orders; checkpoints at 3k, 6k and 9k steps, 9k reported |
| Inference | 0.43 to 0.47 s per model call (10 actions) with ten tests sharing one GPU |

## Code

{% embed https://github.com/johyeongseob/hacktoberfest-2026 %}

Everything for this week is in [`dev-challenge/week-4`](https://github.com/johyeongseob/hacktoberfest-2026/tree/main/dev-challenge/week-4): the plan, the scripted demo recorder, the box drawing, the training-set builder, the test, the results as one line per episode, and the script that draws the chart.

## Why Does Open Innovation Matter?

| Open piece | What it made possible |
| --- | --- |
| Open simulator (LIBERO, robosuite, MuJoCo) | It knows where every object is, so a script writes demos no one recorded, draws the box, and logs the arm's joints to find the phantom twist |
| Open data | The original LIBERO demos are there to mix in, one per table |
| Open weights and training code | I could fine-tune the model, change what it sees, and test it on any item, table and order I chose |
| Open discussion | Others had measured the same shortcut (linked in Week 3), so I knew what kind of ghost I was looking at |

A closed model would have given me a success rate. Open pieces let me find the ghost, watch it leave, and show the robot the way.

## What's Next

The box here is a perfect pointer from the simulator. Next, an open detector has to draw it from the camera image alone, with an open model deciding which item to point at, step by step.

---

**Disclosure:** I set the goal, ran every recording, training and test command, and reviewed every result. An AI coding agent (Claude Code) wrote the scripts with me, analyzed the results, made the charts, and drafted this post.
