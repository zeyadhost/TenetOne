<div align="center">

# TenetOne

**A Minecraft Java 1.8.9 PvP agent trained from randomly initialised weights.**

[quickstart](#quickstart) · [architecture](#architecture) · [training](#training) · [evaluation](#evaluation) · [checkpoints](https://github.com/zeyadhost/TenetOne/releases/tag/checkpoints-2026-12-15)

![TenetOne training telemetry](docs/images/telemetry-xxl.png)

</div>

TenetOne reimplements enough of Minecraft 1.8.9 to train a PvP player without asking
Minecraft to do the training. Several billion ticks later it has measured knockback, a
human hand model, and strong opinions about sprint resets.

Three pieces of engineering fitted together:

1. **A fast 1.8.9 simulator** — vectorised movement, melee, knockback, latency and
   rendering delay, checked against the real server classes with golden traces.
2. **A reinforcement-learning system** — PPO, mirror self-play, a league of historical
   snapshots and scripted exploiter opponents, behaviour cloning from human recordings,
   and policy distillation across model generations.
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
| Human-style behaviour cloning | Working; the policy trains against recordings of real human play |
| Swing-telegraph reading | Live since the xxl generation — the policy sees the opponent's arm |
| Block bridging | Trained policy; strong in simulation, basic live |
| Projectiles, potions, teams, terrain combat | Not implemented |
| Recurrent opponent memory | Not implemented |

The current generation is the **xxl policy**: 57.2M parameters, distilled from the
16-billion-tick v-line and training past it. Earlier generations fought the operator
live; the fight recordings feed the next generation's training data. That loop is the
project.

## Architecture

![TenetOne policy architecture](docs/images/architecture-xxl-v2.png)

The policy is intentionally simple:

- separate actor and critic MLPs, each with four 3072-wide hidden layers;
- LayerNorm and SiLU activations;
- a 69-float player-visible observation vector, including the opponent's swing telegraph;
- 38 actor logits across nine independent categorical action heads;
- PPO with GAE, clipped updates, entropy regularisation and FP16 autocast on the T4.

The action space is close to what a player physically controls. Forward/back, strafe,
jump, sprint, sneak, attack and use are small categorical heads. Mouse movement is binned
— 13 yaw bins, 9 pitch bins — so the policy learns human-scale turns rather than exact
servo control.

The observation vector contains nothing a player couldn't see: no server-side health
flags, no undelayed positions, no hidden state. The policy sees its own state, the
opponent as rendered after latency and entity-render delay, short opponent-motion
memory, the opponent's swing-arm telegraph (the timing read humans use), reach and aim
geometry, hurt flashes, combo counters and its own motor state.

### The opinionated hand

The neural network does not get to move the mouse directly.

`HumanCfg` sits between the policy and the game. It adds mouse inertia and noise, a
150 ms reaction delay, finite click gaps, occasional one-tick key jitter and small costs
for jerk, key churn, sneaking, blocking and looking away from the opponent. The point is
not to make the agent weak; it is to make the learned solution physically possible for a
person and stable when transferred from the simulator to a real server.

## Training

- CPU workers simulate thousands of vectorised duels in parallel;
- experience moves through shared memory;
- the GPU batches policy inference and PPO updates;
- checkpoints are written regularly and old snapshots become future opponents.

The opponent mixture is the curriculum. Scripted exploiter bots (whiff-punisher, spacer,
jitter, frame-perfect finisher) punish specific habits, human-pattern opponents jump-reset
the way real players do, mirror self-play provides the current best opponent, and the
snapshot pool prevents collapse into a narrow exploit of the present self.

When a larger model generation starts, it does not start from zero: `scripts/distill.py`
copies the previous generation's action distributions and value estimates onto positions
both play, so the new brain opens at the old one's level and improves from there.

The base experiment configuration is [`configs/duel.yaml`](configs/duel.yaml). Bridging has
its own environment and curriculum in [`configs/bridge.yaml`](configs/bridge.yaml).

## Evaluation

![TenetOne evaluation snapshot](docs/images/evaluation-xxl.png)

Evaluation is three separate gates, and a checkpoint ships only when all three pass:

1. **Fixed-yardstick probes** — hit rate, combo consistency and hits taken against frozen
   opponents, comparable across generations;
2. **Human-likeness checks** — click rates, turn speeds and key-churn inside human ranges;
3. **Live-server behaviour** — real fights against real players on a vanilla server.

```bash
# Head-to-head in the simulator.
.venv/bin/python scripts/match.py --a checkpoints/large_v9.pt --b strafer --games 200 --stage combo

# Human input and movement distribution checks.
.venv/bin/python scripts/humancheck.py --ckpt checkpoints/large_v9.pt

# Sprint-in control measurements: hit rate, spacing and yaw error.
PYTHONPATH=. .venv/bin/python tools/rush.py checkpoints/large_v9.pt comboer
```

`scripts/match.py` reports win/draw/loss plus combo statistics. Two hundred games is enough
for a smoke test; serious comparisons in this project use 2,000 because small samples move
by several points.

## Quickstart

### Requirements

- Python 3.10 or newer;
- PyTorch with CUDA for training (CPU is enough for small simulator matches);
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

### Download a checkpoint

```bash
mkdir -p checkpoints
gh release download checkpoints-2026-12-15 -R zeyadhost/TenetOne -p large_v9.pt -D checkpoints
```

Without GitHub CLI, download `large_v9.pt` manually from the
[checkpoint release](https://github.com/zeyadhost/TenetOne/releases/tag/checkpoints-2026-12-15).

### Run a simulator match

```bash
.venv/bin/python scripts/match.py --a checkpoints/large_v9.pt --b strafer --games 200 --stage boxing
```

### Fight it on a real server

```bash
.venv/bin/python scripts/play.py --checkpoint checkpoints/large_v9.pt --mode boxing --rounds 5
```

Then join `localhost:25565` with a Minecraft 1.8.9 client. `play.py` downloads the exact
vanilla 1.8.9 server jar if it is missing, builds the arena, kits both players and
referees rounds. By default it records your side of the fight into `recordings/` — a
local relay, not a client mod; nothing is uploaded anywhere. Use `--no-record` to disable.

For a walled armored duel instead of boxing, use `--mode duel`.

## Inference API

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

The hard part is not the forward pass; it is producing honest observations. Use `DuelEnv`
for simulator inference or `mcpvp.live.agent` for a real server rather than hand-building
tensors.

## Train a model

```bash
# Smoke run.
.venv/bin/python -m mcpvp.rl.train \
  --config configs/duel.yaml \
  --set hidden=small workers=1 n_envs=256 total_steps=2e5 run_dir=runs/smoke

# Serious run — resumes automatically from the newest checkpoint in run_dir.
nohup .venv/bin/python -m mcpvp.rl.train \
  --config configs/duel.yaml \
  --set hidden=medium stage=combo run_dir=runs/duel total_steps=2e9 workers=4 \
  >> runs/duel/train.log 2>&1 &
```

The reference configs were sized for 32 CPU cores, 125 GB RAM and a Tesla T4. Reduce
`workers` first on smaller machines. Metrics append to `runs/duel/metrics.jsonl`; the
useful health metrics are `overall_sps`, `train_win`, `cps`, `combo_len`, `kl` and `ent`.
`train_win` is opponent-mix dependent; it is not a strength rating.

## Simulator fidelity

The simulator is not a guess at Minecraft-like movement. `harness/java/Golden.java`
replays scripted inputs through real 1.8.9 server classes, and `tests/test_golden.py`
compares the Python simulator against those traces. Verified mechanics include ground and
air acceleration, sprint modifiers, friction, gravity, jump behavior, entity knockback,
sprint-hit knockback, velocity packets, critical hits, hurt immunity and attack damage.
The exact source-method table is in [`docs/mechanics.md`](docs/mechanics.md).

Known approximations are documented rather than hidden: whole-tick latency, simplified
opponent interpolation, flat arenas, axis-aligned walls, and no projectiles, potions,
hunger, regeneration, enchantments or armor durability.

## Project layout

| Path | Purpose |
|---|---|
| [`mcpvp/sim/duel.py`](mcpvp/sim/duel.py) | Vectorised melee simulator |
| [`mcpvp/rl/env.py`](mcpvp/rl/env.py) | Observations, actions, rewards, human input model, scripted opponents |
| [`mcpvp/rl/vec.py`](mcpvp/rl/vec.py) | Multi-process shared-memory environment workers |
| [`mcpvp/rl/model.py`](mcpvp/rl/model.py) | Actor-critic networks and checkpoint compatibility |
| [`mcpvp/rl/train.py`](mcpvp/rl/train.py) | Duel PPO, league pool, curriculum, evaluation, checkpoints |
| [`scripts/distill.py`](scripts/distill.py) | Policy distillation across model generations |
| [`mcpvp/live/agent.py`](mcpvp/live/agent.py) | Live protocol-47 combat client |
| [`mcpvp/il/replay.py`](mcpvp/il/replay.py) | Reconstructs per-tick actions from recorded human packets |
| [`scripts/`](scripts/) | Evaluation, live duels, play-against-it entrypoint |
| [`tools/`](tools/) | Measurement utilities |
| [`docs/MASTER_PROJECT_HANDOFF.md`](docs/MASTER_PROJECT_HANDOFF.md) | Research history, measured results and open decisions |

## Limits, on purpose

- The agent is not a finished "best PvP player". It is a trainable research system.
- A simulator win is not enough to ship a checkpoint; human input checks and live-server
  behavior are separate gates.
- The public repository does not contain human recordings, private anti-cheat jars,
  Mojang jars or decompiled Minecraft source.
- Anti-cheat results are environment- and version-specific; nothing here claims universal
  zero-detection behavior.
- There is no license file yet. Treat the code as all rights reserved until one is added.
