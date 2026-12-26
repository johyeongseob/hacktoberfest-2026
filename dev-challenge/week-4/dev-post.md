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

<em>Left to right: before fine-tuning, fine-tuned without a box, fine-tuned with the box. All three get the same request, <strong>the cream cheese</strong>, then <strong>the ketchup</strong>, on a table layout and in an item order none of them trained on.</em>

Before fine-tuning (left), the robot puts this table's own item (the bbq sauce) in the basket. Fine-tuned without a box (middle), it picks up three different items, none of them the cream cheese. With the box (right), the cream cheese lands at step 90 and the ketchup at step 191 (20 steps per second).

## One clean setup

All three models are tested on the same 180 episodes, and both fine-tunes train on the same 310 episodes:

| Training set | Episodes |
| --- | --- |
| Single picks: every item of every table once (10 tables × 6 items) | 60 |
| Two-item chains: 24 of the 30 ordered pairs per table | 240 |
| Original LIBERO human demos, one per table | 10 |

- **One demo per task.** In [Week 2](https://dev.to/johyeongseob/for-the-price-of-a-coffee-my-picnic-robot-learned-how-i-talk-11n9), one demo per item gave most of the gain, so each task gets one demo here too. Both fine-tunes use this same small set; only the box differs.
- **A test the robot never trained on.** The test tables are set out in a layout the robot never saw in training. On each table, six item orders (A→B, B→C, …, F→A) are also left out of training (the 6 missing from the 30) and become the unseen-order test. Their reverses (B→A, C→B, …, A→F) are in training and serve as the reference.
- **The box.** The simulator's object positions put a green box on the asked item in both camera images, in training and in the test; once the first item is in the basket, the box moves to the second. The model itself is unchanged.

## Results

![Success rates of the three models on the single-pick and two-item tests](https://raw.githubusercontent.com/johyeongseob/hacktoberfest-2026/main/dev-challenge/week-4/assets/three_conditions_success.png)

**Gray: the haunted robot.** Before fine-tuning, it picks the table's own item every time (10/10) and no other item (0/50). Its 17% on the first of two items is the ghost's free points: all 20 of those successes are episodes whose first item happened to be the table's own (20/20; any other first item: 0/100).

**Blue: the ghost left, and nothing moved in.** After fine-tuning without a box, the table's own item accounts for 10 of the 28 episodes where it lifted a wrong item (36%), down from 23 of 27 (85%). But the robot finds the asked item only 3 times in 50, and two items in order once in 60. Breaking the habit did not teach it to read.

**Orange: the box showed it the way.** With the box, the robot picks other items almost as often as the table's own (74% vs 80%), so the table no longer decides. The first of two items goes in 78% of the time, and both items in order about as often on unseen orders as on trained ones (40% vs 35%), so the robot did not memorize orders. It follows the box.

**Limits:** the box comes from the simulator, so this is the robot with a perfect pointer, not with a detector. One training run per setting, one test layout, simulation only.

## Notes from the Bench: a ghost in my own script

Recording the 300 demos, 13 chains failed on every training layout, all starting with a tall bottle: the arm carried the bottle, then grabbed air at the next item. Logging the joints showed why. Carrying a tall bottle high above the basket pushed the elbow to its joint limit, and the gripper quietly twisted, a phantom twist invisible in the success logs. Carrying it a little lower fixed all 13 and halved those demos' length, to match the human ones.

## How I Built It

| Part | Choice |
| --- | --- |
| Model | [`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero), 450M parameters, LeRobot 0.6.1 |
| Simulation | LIBERO-Object on robosuite and MuJoCo |
| Demos | 300 scripted pick-and-place demos from simulator object poses at one steady pace, plus the 10 original human demos |
| Box | Green box projected from the asked item's simulator position onto both camera images |
| Fine-tuning | Whole model (vision encoder frozen), batch 32, lr 2.5e-5, 9,000 steps, about 75 minutes on one A100; same settings with and without the box |
| Test | 180 episodes on an unseen layout; the 9,000-step checkpoint is reported |
| Inference | 0.43 to 0.47 s per model call (10 actions) with ten tests sharing one GPU |

## Code

{% embed https://github.com/johyeongseob/hacktoberfest-2026 %}

Everything for this week is in [`dev-challenge/week-4`](https://github.com/johyeongseob/hacktoberfest-2026/tree/main/dev-challenge/week-4): the plan, the scripted demo recorder, the box drawing, the training-set builder, the test, the results as one line per episode, and the script that draws the chart.

## Why Does Open Innovation Matter?

| Open piece | What it made possible |
| --- | --- |
| Open simulator (LIBERO, robosuite, MuJoCo) | It knows where every object is, so a script could record the demos, draw the box, and catch the phantom twist |
| Open benchmark and data | LIBERO's tasks and table layouts let me train on some layouts and test on an unseen one, with its human demos mixed in |
| Open weights and training code | I could fine-tune the model, change what it sees, and test it on any item, table and order I chose |
| Open discussion | Others had measured the same shortcut (linked in Week 3), so I knew what kind of ghost I was looking at |

A closed model would have given me a success rate. Open pieces let me find the ghost, watch it leave, and show the robot the way.

## What a Real Robot Would Need

The box here is a perfect pointer from the simulator. A real robot would need a detector to draw it from the camera image alone, and that is a hard step of its own: of five open detectors I tried without fine-tuning, the best found the asked item in only 35 of 120 checks.

---

**Disclosure:** I set the goal, ran every recording, training and test command, and reviewed every result. An AI coding agent (Claude Code) wrote the scripts with me, analyzed the results, made the charts, and drafted this post.
