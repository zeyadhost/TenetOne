# mc-pvp-ai

A Minecraft Java 1.8.9 PvP agent trained from randomly initialised weights with
reinforcement learning and self-play. No existing bot or pretrained model supplies behaviour.

## Status

Working: a vectorised 1.8.9 melee duel simulator checked tick-for-tick against the real game
classes, PPO with league self-play, a staged curriculum, held-out evaluation with Elo,
checkpointing and auto-resume.

The trained policy also plays on a real vanilla 1.8.9 server as an ordinary protocol client
(`mcpvp/live`), with no server movement corrections in testing.

Not built yet: blocks and bridging, projectiles, potions, other game modes, imitation learning from
recordings, recurrent memory for opponent modelling, and the technique database beyond
`docs/mechanics.md`.

## Layout

| Path | Purpose |
|---|---|
| `mcpvp/sim/duel.py` | Vectorised 1.8.9 duel simulator (movement, melee, knockback, latency) |
| `mcpvp/rl/env.py` | Player-visible observations, key/mouse actions, rewards, scripted yardstick bots |
| `mcpvp/rl/vec.py` | Multi-process environment over shared memory |
| `mcpvp/rl/model.py` | Actor-critic network |
| `mcpvp/rl/train.py` | PPO, opponent pool, curriculum, evaluation, Elo, checkpoints |
| `mcpvp/live/` | Protocol-47 client that runs a checkpoint on a real 1.8.9 server |
| `scripts/live_duel.py` | Refereed policy-vs-policy rounds on a real server, with fidelity counters |
| `configs/duel.yaml` | Experiment configuration |
| `harness/java/Golden.java` | Replays scripted inputs through the real 1.8.9 server classes |
| `docs/mechanics.md` | Verified mechanics with source methods |
| `docs/rocket_league_training_methodology.md` | What was carried over from the RLGym tutorial |

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q
```

## Train

```bash
.venv/bin/python -m mcpvp.rl.train --config configs/duel.yaml
```

Rerunning the same command resumes from the newest checkpoint in `run_dir`. Metrics are
appended to `<run_dir>/metrics.jsonl`.

## Play on a real server

Policy vs policy, with the server started and refereed for you (needs the vanilla 1.8.9
`server.jar`):

```bash
.venv/bin/python scripts/live_duel.py --a runs/duel/best.pt --b runs/duel/pool/snap_0000025.pt --rounds 10
```

Quickest way to fight it yourself (starts the server, builds the arena, kits both players):

```
python scripts/play.py --checkpoint runs/duel/best.pt
```
`play.py` also records your side of the fight to `recordings/` (one `.jsonl` per session): the
movement, look, click and sprint/sneak packets your client sent and the opponent updates it
received. It is a plain relay in front of the server, so no client mod is involved and nothing
leaves your machine. These files are the training data for human style. `--no-record` turns it off.


then join `localhost` from a 1.8.9 client. To use a server you run yourself instead:

Against a human: run an offline-mode 1.8.9 server on flat ground, join it with a 1.8.9
client, then

```bash
.venv/bin/python -m mcpvp.live.agent --checkpoint runs/duel/best.pt --host HOST --port 25565 --arena X Y Z
```

Give both players a diamond sword and diamond armor, which is the kit the agent trained with.
The agent was trained inside a 16x16 walled arena centred on `--arena`.

## Regenerating golden traces

Mojang jars and decompiled sources are not in this repository. `scripts/golden.sh` expects
`$MC189/server-mcp.jar`: the 1.8.9 server jar remapped to MCP stable_22 names with
SpecialSource. The recorded traces in `tests/golden/` are enough to run the tests.
