# Hacktoberfest 2026

A month-long exploration of open-weight AI, VLA, Edge AI, and Physical AI.

The robot model, SmolVLA (450M parameters), is small enough to run on a
laptop CPU, though not yet in real time (1.15 s per call for 0.5 s of motion).
Fine-tuning and the larger tests ran on a rented GPU (NVIDIA A100 80 GB).

<p align="center">
  <img src="dev-challenge/week-4/assets/scene3_creamcheese_then_ketchup_three_conditions.webp" alt="Three robots given the same request, cream cheese and then ketchup: before fine-tuning, fine-tuned without a box, and fine-tuned with a green box around the asked item">
</p>

*The same request, "cream cheese, then ketchup", in Week 4. Left to right:
before fine-tuning, fine-tuned, and fine-tuned with a green box around the
asked item. The box comes from the simulator.*

| Success rate | Before fine-tuning | Fine-tuned | Fine-tuned with the box |
| --- | --- | --- | --- |
| One item, not the one the table was trained on (50 episodes) | 0% | 6% | 74% |
| Two items, in an order not trained on (60 episodes) | 0% | 2% | 40% |

Details and the chart: [week-4](dev-challenge/week-4/).

## Goals
- Explore open-weight AI models
- Build VLA/Physical AI projects that can run on the edge
- Participate in DEV Challenges
- Document experiments and learnings

## Projects

```
hacktoberfest-2026/
├── dev-challenge/          # Hacktoberfest DEV Challenge entries
│   ├── week-0-weekend-challenge/  # Shared Workbench Reset Assistant (local open-weight VLM)
│   ├── week-1/             # Picnic Packing with SmolVLA (paraphrased instructions in LIBERO)
│   ├── week-2/             # Teaching the Picnic Robot My Words (SmolVLA fine-tune on a rented GPU)
│   ├── week-3/             # Two items from one sentence (SmolVLA memorized the table, not the words)
│   ├── week-4/             # A green box around the asked item (SmolVLA with and without the box)
│   └── week-beyond/        # Plan: a learned detector draws the box (after the challenge)
├── global-hack-week/       # Global Hack Week: Hacktoberfest challenge write-ups
│   ├── 01-registration.md  # Registration challenges
│   └── github/             # GitHub challenges (Codespaces, repo management, Copilot)
├── devrelay/               # DevRelay usage notes and reviewed agent session transcripts
└── models/                 # Shared local model weights; excluded from Git
```

### DEV Challenge entries

| Folder | Theme | Project | Post |
| --- | --- | --- | --- |
| [week-0-weekend-challenge](dev-challenge/week-0-weekend-challenge/) | Build for a Friend: solve a real problem for someone you know | Shared Workbench Reset Assistant: a local open-weight VLM helps a coworker put the workbench back | [DEV](https://dev.to/johyeongseob/where-did-this-go-a-local-ai-workbench-reset-assistant-for-a-coworker-42co) |
| [week-1](dev-challenge/week-1/) | Touch Grass: get people off the screen and into the world | Can I ask a robot to pack my picnic in my own words? SmolVLA in LIBERO, no training | [DEV](https://dev.to/johyeongseob/can-i-ask-a-robot-to-pack-my-picnic-in-my-own-words-40f2) |
| [week-2](dev-challenge/week-2/) | Side Hustle: build something someone would actually pay for | Teaching the picnic robot my words: fine-tuning SmolVLA with one demo per item on a rented GPU | [DEV](https://dev.to/johyeongseob/for-the-price-of-a-coffee-my-picnic-robot-learned-how-i-talk-11n9) |
| [week-3](dev-challenge/week-3/) | Slow and Steady: build something that rewards laziness | Two items from one lazy sentence: SmolVLA turns out to have memorized the table, not the item name | [DEV](https://dev.to/johyeongseob/my-picnic-robot-memorized-the-table-not-my-words-1dd5) |
| [week-4](dev-challenge/week-4/) | Ghost in the Machine: build something spooky, or something that honors the past | Breaking that habit: the same fine-tuning with and without a green box around the asked item (two items in order: 2% without, 40% with a box from the simulator) | [DEV](https://dev.to/johyeongseob/my-picnic-robot-is-haunted-by-the-table-it-trained-on-5ej0) |

On the Hugging Face Hub:

- Model: [johyeongseob/smolvla-libero-picnic-wordings](https://huggingface.co/johyeongseob/smolvla-libero-picnic-wordings),
  SmolVLA fine-tuned in Week 2 (six checkpoints, Apache-2.0)
- Data set: [johyeongseob/libero-object-picnic-pairs](https://huggingface.co/datasets/johyeongseob/libero-object-picnic-pairs),
  the 300 scripted episodes of Week 4, recorded again with simulator states (Apache-2.0)

After the challenge: [week-beyond](dev-challenge/week-beyond/) plans to replace the simulator's box with a learned detector.

## Development Environment

| Component | Configuration |
| --- | --- |
| Host | Windows |
| CPU | Intel Core Ultra X7 358H; 16 logical CPUs visible in WSL |
| GPU | Intel Arc B390 (integrated; not used for the models) |
| Rented GPU | NVIDIA A100 80 GB on RunPod, for fine-tuning and the larger tests |
| RAM | 32 GB |
| Runtime | WSL with Ubuntu 24.04 LTS |
| Shell for project commands | Bash in Ubuntu |
| Python | 3.12.3 |

## License

Copyright 2026 Hyeongseob Jo. The code and writing in this repository are
licensed under the [Apache License 2.0](LICENSE).

Models, data and simulators used here keep their own licenses:

| Used | License |
| --- | --- |
| [LeRobot](https://github.com/huggingface/lerobot), [`lerobot/smolvla_libero`](https://huggingface.co/lerobot/smolvla_libero), [`lerobot/libero`](https://huggingface.co/datasets/lerobot/libero) | Apache-2.0 |
| [SmolVLM2](https://huggingface.co/HuggingFaceTB/SmolVLM2-500M-Video-Instruct) (Weekend Challenge) | Apache-2.0 |
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) (scenes and assets in the videos); [LIBERO datasets](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets) | MIT; Apache-2.0 |
| [robosuite](https://github.com/ARISE-Initiative/robosuite) | MIT |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache-2.0 |
| [TTU Dataset](https://github.com/rllab-snu/TTU-Dataset) (sample images in [`week-0-weekend-challenge/data`](dev-challenge/week-0-weekend-challenge/data)) | MIT, as stated upstream ([notice](dev-challenge/week-0-weekend-challenge/data/LICENSE.txt)) |
