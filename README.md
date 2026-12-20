<div align="center">

# TenetOne

**A Minecraft Java 1.8.9 PvP agent trained from randomly initialised weights.**

[quickstart](#quickstart) · [architecture](#architecture) · [training](#training) · [evaluation](#evaluation) · [checkpoints](https://github.com/zeyadhost/TenetOne/releases/tag/checkpoints-2026-12-15)

![TenetOne training telemetry](docs/images/training-telemetry.png?v=2)

</div>

TenetOne began with a bad idea: reimplement enough of Minecraft 1.8.9 to train a PvP
player without asking Minecraft to do the training. Several billion ticks later, the bad
idea is still here — it just has measured knockback, a hand model, and strong opinions
about sprint resets.

The project is three pieces of engineering fitted together:

1. **A fast 1.8.9 simulator** — vectorised movement, melee, knockback, latency and
   rendering delay, checked against the real server classes with golden traces.
2. **A reinforcement-learning system** — PPO, mirror self-play, a league of historical
   snapshots, scripted reference opponents, curriculum stages and checkpointed evaluation.
3. **A live protocol client** — the same checkpoint joins a vanilla 1.8.9 server and
   plays using ordinary client inputs: movement keys, mouse motion, sprint/sneak packets,
   swings and block placement.

The live policy gets no extra reach, no server-side help and no impossible inputs. Some
*training-only* sparring opponents are deliberately unfair so the learner has to deal with
bad fights; those advantages are never part of the shipped agent.

## Current state

TenetOne is a working research project, not a finished competitive player.

| Area | State |
|---|---|
| Walled melee duels | Working simulator, training and live client |
| Open-ground boxing | Working in training, live play and evaluation |
| Human-like input constraints | Implemented and continuously measured |
| Block bridging | Trained policy; simulator evaluation is strong, live validation exists but the style is still basic |
| Human replay reconstruction | Experimental; useful measurements exist, direct imitation is not ready |
| Anti-cheat validation | Private local test harnesses; results are reported per run, never treated as a universal guarantee |
| Projectiles, potions, teams, terrain combat | Not implemented |
| Recurrent opponent memory | Not implemented |

The last human-played checkpoint is `large_v9.pt`. In the 15 December boxing playtest the
human won the set 3–0: `100–90`, `100–83`, `100–71`. That result is more useful than a
victory screenshot: the current work is aimed at combo retention, faster human-like swing
bursts and tracking opponents who attack from the side.

## Architecture

![TenetOne policy architecture](docs/images/architecture.png?v=2)

The large duel policy is intentionally simple:

- separate actor and critic MLPs, each with four 3072-wide hidden layers (57.2M parameters in the xxl policy);
- LayerNorm and SiLU activations;
- a 69-float player-visible observation vector, including the opponent's swing telegraph memory;
- 38 actor logits split across nine independent categorical action heads;
- PPO with GAE, clipped updates, entropy regularisation and FP16 autocast on the T4.

The action space is close to what a player physically controls. Forward/back, strafe,
jump, sprint, sneak, attack and use are small categorical heads. Mouse movement is not a
continuous regression output: yaw uses 13 bins and pitch uses 9 bins, so the policy learns
human-scale turns rather than exact servo control.

The observation vector is equally important. It contains no server-side health flags,
undelayed opponent positions or hidden state. The policy sees its own state, the opponent
as rendered after latency and entity-render delay, short opponent-motion memory, the opponent's
swing-arm telegraph (the timing read humans use), reach and aim geometry, hurt flashes, combo
counters and its own motor state.

### The opinionated hand

The neural network does not get to move the mouse directly.

`HumanCfg` sits between the policy and the game. It adds mouse inertia and noise, a
150 ms reaction delay, finite click gaps, occasional one-tick key jitter and small costs
for jerk, key churn, sneaking, blocking and looking away from the opponent. The point is
not to make the agent weak; it is to make the learned solution physically possible for a
person and stable when transferred from the simulator to a real server.

## Training

Training uses a split workload:

- CPU workers simulate thousands of vectorised duels in parallel;
- experience moves through shared memory;
- the GPU batches policy inference and PPO updates;
- mirror games train both sides, while snapshot-pool and scripted games train only the learner;
- checkpoints are written regularly and old snapshots become future opponents.

The opponent mixture is the curriculum. Scripted bots provide stable targets (`strafer`,
`rusher`, `circler`), mirror self-play provides the current best opponent, and the snapshot
pool prevents the run from collapsing into a narrow exploit of its present self.

The base experiment configuration is [`configs/duel.yaml`](configs/duel.yaml). Bridging has
its own PPO environment, observation layout and curriculum in
[`configs/bridge.yaml`](configs/bridge.yaml) plus [`mcpvp/rl/bridge.py`](mcpvp/rl/bridge.py).

One operational detail matters: `--set key=value` only overrides top-level YAML keys. To
change nested PPO or reward values, copy and edit the config file.

## Evaluation

![TenetOne simulator evaluation snapshot](docs/images/evaluation-snapshot.png?v=2)

This is a real evaluation snapshot, not a benchmark cleaned up for the front page. The
current experimental large checkpoint is stronger than `v9` in open boxing, but weaker in
the mixed gate. That means it does **not** replace the human-played model yet.

The repository keeps the plotted data in
[`docs/evals/2026-12-15-large-combo07.json`](docs/evals/2026-12-15-large-combo07.json).
“Unvalidated” is doing real work in that sentence: simulator strength, human-ness and
live-server behaviour are separate gates.

Useful evaluation commands:

```bash
# Head-to-head in the simulator.
.venv/bin/python scripts/match.py \
  --a checkpoints/large_v9.pt \
  --b checkpoints/large_v9.pt \
  --games 200 --stage boxing

# Compare against a scripted reference opponent.
.venv/bin/python scripts/match.py \
  --a checkpoints/large_v9.pt \
  --b strafer \
  --games 200 --stage combo

# Human input and movement distribution checks.
.venv/bin/python scripts/humancheck.py --ckpt checkpoints/large_v9.pt

# Sprint-in control measurements: hit rate, spacing and yaw error.
PYTHONPATH=. .venv/bin/python tools/rush.py checkpoints/large_v9.pt rusher
```

`scripts/match.py` reports win/draw/loss plus mean combo length, share of hits in 3+ hit
runs, longest run and hits per game. Two hundred games is enough for a smoke test; serious
comparisons in this project use 2,000 because small samples move by several points.

## Quickstart

### Requirements

- Python 3.10 or newer;
- PyTorch with CUDA for training (CPU installation is enough for small simulator matches);
- Java on `PATH` for the live server harness;
- Minecraft Java Edition 1.8.9 if you want to fight the agent yourself.

### Install

```bash
git clone https://github.com/zeyadhost/TenetOne.git
cd TenetOne

python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
```

If your CUDA driver does not match the `cu130` wheel, install the PyTorch build that does.
Training code uses FP16 autocast and `GradScaler`; do not substitute BF16 on pre-Ampere
cards such as the T4.

### Download a checkpoint

Checkpoint files are release assets, not git objects.

```bash
mkdir -p checkpoints
gh release download checkpoints-2026-12-15 \
  -R zeyadhost/TenetOne \
  -p large_v9.pt \
  -D checkpoints
```

Without GitHub CLI, download `large_v9.pt` manually from the
[checkpoint release](https://github.com/zeyadhost/TenetOne/releases/tag/checkpoints-2026-12-15)
and place it in `checkpoints/`.

`large_v9.pt` is the last checkpoint played by a person. Files named `latest` are training
snapshots with optimizer state; they are useful for research resumes, not validated models.

### Run a simulator match

```bash
.venv/bin/python scripts/match.py \
  --a checkpoints/large_v9.pt \
  --b strafer \
  --games 200 \
  --stage boxing
```

### Fight it on a real server

```bash
.venv/bin/python scripts/play.py \
  --checkpoint checkpoints/large_v9.pt \
  --mode boxing \
  --rounds 5
```

Then join `localhost:25565` with a Minecraft 1.8.9 client.

`play.py` downloads the exact vanilla 1.8.9 server jar if it is missing, starts a local
offline-mode server, builds the arena, kits both players and referees rounds. By default it
also records your side of the fight into `recordings/`; use `--no-record` to disable that.
The recorder is a local relay, not a client mod, and the files are not uploaded anywhere by
this project.

For a walled armored duel instead of boxing:

```bash
.venv/bin/python scripts/play.py \
  --checkpoint checkpoints/large_v9.pt \
  --mode duel \
  --rounds 5
```

## Inference API

The checkpoint format is a normal PyTorch checkpoint. Reconstructing the model is small
enough to show directly:

```python
import torch

from mcpvp.rl.env import OBS_DIM
from mcpvp.rl.model import Policy, fit_obs

ckpt = torch.load("checkpoints/large_v9.pt", map_location="cpu")
net = Policy(ckpt["cfg"]["hidden"])
state, _ = fit_obs(ckpt["model"])
net.load_state_dict(state)
net.eval()

obs = torch.zeros(1, OBS_DIM)       # normally produced by DuelEnv.obs()
action, logp = net.act(obs)
print(action)
```

The hard part is not the forward pass; it is producing honest observations. In practice,
use `DuelEnv` for simulator inference or `mcpvp.live.agent` for a real server rather than
hand-building tensors.

## Train a model

A small smoke run on an 8-core machine:

```bash
.venv/bin/python -m mcpvp.rl.train \
  --config configs/duel.yaml \
  --set hidden=small workers=1 n_envs=256 total_steps=2e5 run_dir=runs/smoke
```

A serious run needs many more environments and steps. The reference configs were sized for
32 CPU cores, 125 GB RAM and a Tesla T4. Reduce `workers` first on smaller machines; reduce
`n_envs` and `ppo.minibatch` together if memory becomes the limit. `workers` should leave
several CPU cores for the learner process and evaluation.

Training resumes automatically from the newest checkpoint in `run_dir`:

```bash
nohup .venv/bin/python -m mcpvp.rl.train \
  --config configs/duel.yaml \
  --set hidden=medium stage=combo run_dir=runs/duel total_steps=2e9 workers=4 \
  >> runs/duel/train.log 2>&1 &
```

Metrics are appended to `runs/duel/metrics.jsonl`. The useful health metrics are
`overall_sps`, `train_win`, `accuracy`, `cps`, `combo_len`, `combo_share`, `kl` and `ent`.
`train_win` is opponent-mix dependent; it is not a strength rating.

Bridging is a separate trainer:

```bash
.venv/bin/python -m mcpvp.rl.train_bridge \
  --config configs/bridge.yaml \
  --set workers=1 n_envs=256 total_steps=1e5 run_dir=runs/bridge-smoke
```

## Simulator fidelity

The simulator is not a guess at Minecraft-like movement. `harness/java/Golden.java`
replays scripted inputs through real 1.8.9 server classes, and `tests/test_golden.py`
compares the Python simulator against those traces.

Verified mechanics include ground and air acceleration, sprint modifiers, friction,
gravity, jump behavior, entity knockback, sprint-hit knockback, velocity packets,
critical hits, hurt immunity and attack damage. The exact source-method table is in
[`docs/mechanics.md`](docs/mechanics.md).

To regenerate the golden traces yourself, supply a remapped 1.8.9 server jar outside the
repository and run:

```bash
MC189=$HOME/data/mc189 ./scripts/golden.sh
```

Mojang jars and decompiled source are deliberately not committed. The tests use the
recorded traces already present in `tests/golden/`.

Known approximations are documented rather than hidden: whole-tick latency, simplified
opponent interpolation, flat arenas for combat, axis-aligned walls, and no projectiles,
potions, hunger, regeneration, enchantments or armor durability.

## Regenerating the README figures

The figures in `docs/images/` are generated from real project data. They are committed so
the README does not depend on private training logs.

```bash
.venv/bin/pip install -e '.[docs]'
.venv/bin/python tools/make_readme_assets.py \
  --large-metrics runs/large_v4/metrics.jsonl \
  --bridge-metrics runs/bridge/metrics.jsonl
```

The evaluation figure reads the committed JSON snapshot. The training figure needs local
training logs because `runs/` is git-ignored.

## Project layout

| Path | Purpose |
|---|---|
| [`mcpvp/sim/duel.py`](mcpvp/sim/duel.py) | Vectorised melee simulator: movement, combat, knockback, latency |
| [`mcpvp/sim/world.py`](mcpvp/sim/world.py) | Voxel collision and block placement used by bridging |
| [`mcpvp/rl/env.py`](mcpvp/rl/env.py) | Observations, actions, rewards, human input model, scripted opponents |
| [`mcpvp/rl/vec.py`](mcpvp/rl/vec.py) | Multi-process shared-memory environment workers |
| [`mcpvp/rl/model.py`](mcpvp/rl/model.py) | Actor-critic network definitions and checkpoint compatibility |
| [`mcpvp/rl/train.py`](mcpvp/rl/train.py) | Duel PPO, league pool, curriculum, Elo evaluation, checkpoints |
| [`mcpvp/rl/bridge.py`](mcpvp/rl/bridge.py) | Bridging observations, rewards and curriculum environment |
| [`mcpvp/rl/train_bridge.py`](mcpvp/rl/train_bridge.py) | Bridging PPO trainer |
| [`mcpvp/live/agent.py`](mcpvp/live/agent.py) | Live protocol-47 combat client |
| [`mcpvp/live/bridge.py`](mcpvp/live/bridge.py) | Live protocol bridging client |
| [`mcpvp/live/record.py`](mcpvp/live/record.py) | Local packet recorder used for human-play recordings |
| [`agent/recorder/`](agent/recorder/) | Java-agent real-server packet recorder for Minecraft 1.8.9 clients |
| [`mcpvp/il/replay.py`](mcpvp/il/replay.py) | Reconstructs per-tick actions from recorded human packets |
| [`scripts/`](scripts/) | Training evaluation, live duels, live bridging, play-against-it entrypoint |
| [`tools/scanrec.py`](tools/scanrec.py) | Summarizes real-server/relay packet recordings: clicks, bursts, aim, hits and entity motion |
| [`tools/hitmove.py`](tools/hitmove.py) | Measures a checkpoint's forward-speed curve around landed hits |
| [`harness/java/Golden.java`](harness/java/Golden.java) | Real-server-class golden trace harness |
| [`tests/`](tests/) | Simulator, packet, replay and golden-trace tests |
| [`tools/`](tools/) | Measurement and documentation utilities |
| [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | Operational runbook for training, validation, packaging and publishing |
| [`docs/mechanics.md`](docs/mechanics.md) | Verified mechanics table with source methods |
| [`docs/MASTER_PROJECT_HANDOFF.md`](docs/MASTER_PROJECT_HANDOFF.md) | Research history, measured results and open decisions |

## Limits, on purpose

- The agent is not a finished “best PvP player”. It is a trainable research system with a
  real model attached.
- A simulator win is not enough to ship a checkpoint. Human input checks and live-server
  behavior are separate gates.
- The public repository does not contain human recordings, private anti-cheat jars,
  Mojang jars or decompiled Minecraft source.
- Anti-cheat results are environment- and version-specific. This repository does not claim
  universal zero-detection behavior.
- Recorded human replay reconstruction is still lossy, so direct imitation would amplify
  artifacts before it amplified style.
- There is no license file yet. Treat the code as all rights reserved until one is added.

## Where this goes next

The near-term work is unglamorous and measurable: faster human-like swing bursts without
losing hit conversion, longer combos after the first hit, better tracking when the opponent
attacks from the side, stronger human-derived opponents, cleaner replay reconstruction and
more bridging styles. After that: recurrent opponent memory and more game modes.

The methodology debt is documented in
[`docs/rocket_league_training_methodology.md`](docs/rocket_league_training_methodology.md):
what came from the RLGym-style training playbook, what did not, and what this project had
to invent because Minecraft PvP is not Rocket League with swords.
