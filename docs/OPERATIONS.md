# TenetOne operations guide

How to set up, train, evaluate, test on real servers, package and publish. Written for the
session that takes the project over. Background and history are in
`MASTER_PROJECT_HANDOFF.md`; this file is only the procedures. Commands run from the repo
root unless stated.

## 1. Setup on a new machine
```bash
python3 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cu130   # match your driver
.venv/bin/pip install -e '.[dev]'
.venv/bin/pytest -q                                   # expect 87 passed
MC189=$HOME/data/mc189 ./scripts/golden.sh            # expect exit 0 (needs ~/data/mc189 and Java 8)
```
Paths the scripts expect (not in the public repo; they come from the handoff archives):
`~/data/mc189` (vanilla 1.8.9 server jar and decompiled source), `~/data/ac/grim`,
`~/data/ac/intave` (Paper 1.8.8 servers with the plugin installed), `~/data/gate` (reference
checkpoints), `~/data/human` (the owner's recordings). `runs/` is git-ignored.

## 2. Sizing training to the machine
The parent ran three trainers on one T4 with 32 cores and 125 GB RAM. Settings that matter:

| setting | parent value | what it costs | if the machine is smaller |
|---|---|---|---|
| `workers` | large 14, medium 12 | one CPU process each | keep the sum of all trainers' workers at or below cores minus 4 |
| `n_envs` | 16384 | RAM in workers, GPU memory for the rollout | halve it together with `ppo.minibatch` (it need not divide evenly by `workers`) |
| `ppo.minibatch` | 32768 | GPU memory | halve if CUDA runs out of memory |
| trainers at once | 3 | they share one GPU | run only the large one first; it has priority |

Check before starting: `nproc`, `free -g`, `nvidia-smi`. T4 and other pre-Ampere cards: FP16
autocast with GradScaler only, which is what the code does. Do not switch to BF16.
Throughput reference on the parent: large about 46 to 60k steps/s with all three running.
Changing `n_envs` or `workers` on resume is safe: environments are rebuilt on every start.
Changing `hidden` is not; the checkpoint fixes the model size.

## 3. Training
A trainer resumes from the newest `ckpt_*.pt` in its `run_dir`. Rerunning the same command
continues the run. Weights, optimizer and GradScaler state are restored; RNG and in-flight
environment state are not, so a resume is close but not bit-exact.

```bash
# large (priority)
nohup .venv/bin/python -m mcpvp.rl.train --config runs/large_v4/config_combo07.yaml \
  --set hidden=large stage=combo run_dir=runs/large_v4 total_steps=2e10 workers=14 \
  >> runs/large_v4/train.log 2>&1 &
# medium
nohup .venv/bin/python -m mcpvp.rl.train --config runs/medium_v3/config_combo06.yaml \
  --set stage=combo run_dir=runs/medium_v3 total_steps=2e10 workers=12 \
  >> runs/medium_v3/train.log 2>&1 &
# bridging
nohup .venv/bin/python -m mcpvp.rl.train_bridge --config configs/bridge.yaml \
  --set total_steps=3e9 >> runs/bridge/train.log 2>&1 &
```
- `--set key=value` only sets top-level keys. `--set ppo.lr=...` does nothing useful (it
  creates a key literally named `ppo.lr`). To change nested values, copy the config and edit it.
  The large run has therefore always trained at `ppo.lr: 2.0e-4`.
- Stop a trainer with `kill <pid>` of the main process, right after a checkpoint line appears
  in the log, so little work is lost. Shared-memory leak warnings on exit are harmless.
- Before any risky change: `cp runs/<run>/ckpt_<newest>.pt ~/data/gate/<name>.pt`.
- A checkpoint is written every 25 iterations and a pool snapshot is added at the same time.
  The pool keeps 24 snapshots in `runs/<run>/pool/`.

Reading the log (one line every 5 iterations):
`train_win` share of training games won (opponent mix dependent, not a strength measure);
`cps` clicks per second; `combo_len` mean hits in a row; `combo_share` share of hits that are
in runs of 3 or more; `combo_taken_len` the same against it; `kl` should stay near 0.005 to
0.02; `ent` falls slowly. Strength is only measured by head-to-head matches (section 4).

Changing what it learns:
- Rewards and opponent mix live in the run's config (`reward:`, `opponents:`).
- Scripted opponents are in `mcpvp/rl/env.py` (`BOTS`, `scripted_actions`). `rusher` sprints in
  without swinging; `circler` comes in from the side. A new opponent name gets an Elo entry
  automatically on resume.
- The hand and eye model (`HumanCfg` in `env.py`) is what keeps it human. Do not loosen it to
  gain strength.
- A bigger model that trails a smaller one: `scripts/distill.py --teacher SMALL --student BIG
  --out OUT --minutes 35`, then continue PPO from OUT. This is what made the large overtake.

## 4. Evaluation in the simulator
```bash
.venv/bin/python scripts/match.py --a NEW.pt --b ~/data/gate/L_v9.pt --games 2000 --stage combo
.venv/bin/python scripts/match.py --a NEW.pt --b rusher --games 2000 --stage combo
.venv/bin/python scripts/match.py --a NEW.pt --b OLD.pt --games 2000 --stage combo --b-reach 1.0
.venv/bin/python scripts/humancheck.py --ckpt NEW.pt        # must print failed: [] and human: true
PYTHONPATH=. .venv/bin/python tools/rush.py NEW.pt rusher           # hits/s and distance against the sprint-in opponent
```
Use 2,000 games; with fewer the win rate moves by several points between runs. `tools/` holds
the one-off analysis scripts (`an.py`, `an2.py` read a recording; `timetest.py` checks the
round clock). They contain hard-coded paths; edit before use.

## 5. Real-server tests
The test servers are private and local. Both sides are our own client.
```bash
# Grim, walled duels
.venv/bin/python scripts/live_duel.py --a NEW.pt --b NEW.pt --rounds 16 \
  --jar ~/data/ac/grim/paper.jar --workdir ~/data/ac/grim --log /tmp/grim_walled.log
# Grim, boxing first to 100
.venv/bin/python scripts/live_duel.py --a NEW.pt --b NEW.pt --rounds 5 --boxing 100 \
  --jar ~/data/ac/grim/paper.jar --workdir ~/data/ac/grim --log /tmp/grim_box.log
# Intave: same commands with ~/data/ac/intave
# bridging
.venv/bin/python scripts/live_bridge.py --checkpoint runs/bridge/ckpt_NEWEST.pt --runs 40 \
  --gaps 4 8 12 15 --jar ~/data/ac/grim/paper.jar --workdir ~/data/ac/grim --log /tmp/grim_bridge.log
```
Reading results:
- The script's last line gives round results and `moved wrongly`. That count must be 0.
- Grim writes its flags to the server console, so they are in the `--log` file:
  `grep -ci "failed" /tmp/grim_walled.log`.
- Intave does NOT write detections to the console. Read
  `~/data/ac/intave/plugins/Intave/logs/intave<date>.log` and count lines added by the run.
  Reading only the console once produced a false "clean" report.
- This Intave build (15.0.0-pre8, cloud checks off) also flags an unmodified 1.8.9 client, and
  its movement check disagrees with the 1.8.9 client code after a sprint hit. Never report
  "zero Intave flags" without the plugin log, and never tune the bot to dodge that check.
- Results vary run to run. One clean run is not a result; repeat before reporting.

## 6. Gate before anything replaces the owner's model
All of these, on the exact file to be shipped:
1. beats `~/data/gate/L_v9.pt` over 2,000 simulator games;
2. `humancheck.py` passes;
3. Grim walled 16 rounds and Grim boxing 5 rounds to 100: 0 flags, 0 moved wrongly;
4. Intave run read from the plugin log, reported with its real count;
5. `pytest` 87 passed and `golden.sh` exit 0 if code changed.
Then the owner plays it. His result outranks the simulator.

## 7. Packaging for the owner (Windows)
Copy the previous package folder (`~/data/pkg/mc-pvp-ai-v9`), replace the source directories
with the current tree and the checkpoints with the new ones (`best.pt` is the default the
launcher loads; keep older ones beside it as `previous.pt`, `medium.pt`), then
`cd ~/data/pkg && zip -qr mc-pvp-ai-v10.zip mc-pvp-ai-v10`. Rules: a new number every time, no
spaces in the name, and send him these lines with the number changed:
```
cd %USERPROFILE%
tar -xf Downloads\mc-pvp-ai-v10.zip
cd mc-pvp-ai-v10
..\.venv\Scripts\pip install -e ".[dev]"
..\.venv\Scripts\python scripts\play.py
```
`play.py` starts a 1.8.9 server on his PC, joins the bot, defaults to boxing first to 100, and
records his play into `recordings/`. Ask him to send that file back.

## 8. GitHub
Repository: https://github.com/zeyadhost/TenetOne (public), branch `master`.
- Commit and push every code or docs change as it is made.
- Checkpoints go up as release assets, not into git:
  `gh release create checkpoints-<date> FILES -R zeyadhost/TenetOne --title ... --notes ...`.
  Say in the notes which file is validated and which are training snapshots.
- The owner chose: code, docs and checkpoints only. Never push his recordings, session
  history, Mojang jars or decompiled source, or the anti-cheat jars.
- Keep `docs/MASTER_PROJECT_HANDOFF.md` current with each experiment, result and decision.

## 9. Reporting to the owner
Start every message with `[P]` on its own line. Short and plain. Report measured numbers,
say what was not tested, and correct earlier statements as soon as they turn out wrong.
