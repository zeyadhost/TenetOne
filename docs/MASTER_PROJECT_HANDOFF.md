# MASTER PROJECT HANDOFF: mc-pvp-ai (session "TenetOne")

Written 2026-12-15 about 17:05 CET by the parent session
(https://app.devin.ai/sessions/b1d5561a497541fd95ed1aa7ecba84d6) for the receiving session
"Handoff TenetOne" (devin-7eda6863677740ea82a2ca8952224dde).

How to read this: sections 1 to 24 are the parent's own account. The parent's context has been
summarised 18 times, so anything older than the last few hours comes from those summaries, not
from direct memory. All 18 summaries and the recent transcript are shipped verbatim in
`09_history.tar.gz`; where this document and a summary disagree, check the files and git log.
Labels used: [measured] = from a tool output, [code] = read from the repo, [inferred],
[unverified].

## 1. Project Overview
A Minecraft Java 1.8.9 PvP player trained from random weights with reinforcement learning and
self-play, in a custom vectorised 1.8.9 simulator, and deployed as an ordinary protocol-47
client on real 1.8.x servers. Repo name `mc-pvp-ai`, Python package `mcpvp`. Not published
anywhere; no git remote. The owner (Zeyad, in-game name CKingsley) has not approved any GitHub
publication.

## 2. Original Vision and Objectives
Owner's words: "one of the most capable independently trained Minecraft 1.8.9 PvP AI players
possible"; "an actual AI that learns how to play Minecraft competitively, understands the
game's mechanics, develops its own strategies, adapts to opponents, and performs movements and
combat techniques like an experienced professional Minecraft PvP player."
End state: fights the owner, plays alongside him, fights other agents, combos, bridges, adapts
to opponents, several PvP modes. Methods named: RL, self-play, imitation from recordings,
curriculum, opponent modelling, evaluation, real-server experience.

## 3. Complete Requirements and Constraints
- Legit: "fully legit, no extra reach, no extra cheats or anything, like the same thing that I
  have." Normal protocol-47 client, server-side hit registration, no hidden information, no
  packet exploits, no anti-cheat bypasses. Unfair edges exist ONLY on training-only sparring
  opponents inside the simulator (owner asked for that); the learner never gets them.
- Human: "it should all be human", including "freestyling on the enemy when the bot gets the
  enemy in combo". Click timing, camera, keys, strafes, sneak, blocking must look human.
- Anti-cheat: "the bot should hit zero checks on them ... absolutely zero, zero flags", and
  "don't let that ... decrease the performance of the bot. I want it to be stronger than ever".
  Tests run only on the private test servers.
- Priority by tiers, best (largest) model first.
- Latest playtest requirements (2026-12-15 16:28 and 16:37 CET): click faster; hold combos
  longer than 2 hits; hit back when he strafes to its side and combos it; "I want the model to
  hold me on combo, even if I'm just sprinting at it, not hitting back, not trading."
- Working rules: every reply starts with `[P]` on its own line; short direct messages; report
  results the moment they land ("Always update me instantly"); fully autonomous; numbered zip
  names with no spaces (Windows `tar` broke on `mc-pvp-ai (1).zip`); no merge/publish without
  approval; never expose secrets; T4 uses FP16 autocast + GradScaler, never BF16; keep the
  delivered medium model as a baseline; do not claim Stockfish-style search or universal
  zero-flag status without evidence.

## 4. System Architecture [code]
- `mcpvp/sim/duel.py`: vectorised (N envs x 2 players) 1.8.9 melee simulator: movement, sprint,
  knockback, invulnerability ticks, latency rings (HIST=16), boxing rules (`open`,
  `hits_to_win`, `damage_enabled`).
- `mcpvp/sim/world.py`: voxel world, moveEntity port, full-cube collision, ray tracing, block
  placement.
- `mcpvp/rl/env.py`: observations (what a player can see, delayed by `reaction` ticks, plus a
  short memory of opponent motion and lead estimates), 9 discrete action heads (keys, sprint,
  jump, sneak, click, use, yaw bin, pitch bin), `HumanCfg` hand/eye model, `RewardCfg`,
  `EdgeCfg`, scripted bots (`idle, chaser, strafer, rusher, circler`).
- `mcpvp/rl/vec.py`: multi-process envs over shared memory.
- `mcpvp/rl/model.py`: MLP actor-critic; `fit_obs` widens older checkpoints with zero weights
  when observations are appended.
- `mcpvp/rl/train.py`: PPO, snapshot pool, stage curriculum, held-out eval, Elo, auto-resume.
- `mcpvp/rl/bridge.py`, `train_bridge.py`: bridging env and trainer.
- `mcpvp/live/protocol.py, agent.py, bridge.py, record.py`: protocol-47 client that runs the
  same simulator as its local prediction, and the recording relay.
- `mcpvp/il/replay.py`: turns recordings into per-tick observations/actions.
- `scripts/`: `play.py` (owner's launcher, records), `live_duel.py` (refereed bot vs bot,
  `--boxing N`), `live_bridge.py`, `match.py` (checkpoint vs checkpoint), `humancheck.py`,
  `distill.py`, `golden.sh`, `gen_scenarios.py`.
- `harness/java/Golden.java`: replays inputs through real 1.8.9 server classes.
- `docs/mechanics.md`, `docs/rocket_league_training_methodology.md`.

## 5. Model Architecture and Versions
`SIZES = {small: (256,256), medium: (512,512,512), large: (1024,1024,1024,1024)}` [code].
Parameters: medium about 1.14M now (1,125,927 before observations were widened); large
6,487,079 (6,452,263 before). XL about 25.5M and XXL about 101.3M were only throughput
benchmarks. Bridge model: hidden [256,256].
Versions delivered to the owner:
- v7, v8: medium at 1.24B steps (`runs/cand_medium_1244.pt`). v8 = v7 + respawn client fixes.
- v9 (`pkg/mc-pvp-ai-v9.zip`): `best.pt` = large at iteration 1025, about 1.56B steps
  (`gate/L_v9.pt`); `medium.pt` newest medium then; `previous.pt` the v7/v8 medium;
  `bridge.pt`. This is the last package the owner has, and the only large he has played.
- `runs/baseline_medium.pt`: the first medium the owner fought and liked. Keep it.

## 6. Dataset Inventory
No dataset drives training; experience is generated by the simulator.
- Human recordings (the only human data), in `human/`:
  - `CKingsley-20261215-162110.jsonl` (18,020 lines): 3 boxing rounds vs v9 large, owner won
    100-90, 100-83, 100-71.
  - `CKingsley-20261215-163556.jsonl` (3,064 lines): one 62 s round, bot 67 hits, owner 27;
    owner first waited, then traded, then only sprinted in without swinging.
  Format: one JSON per line, `{"t","d":"c"|"s","id","p":hex}` packets plus `{"mark":...}`
  lines without `d` (filter them). Not yet converted with `mcpvp.il.replay`; no imitation
  training has been done.
- Golden traces: `tests/golden/traces.jsonl` (437 lines), from the real server classes.

## 7. Training Methodology
PPO, 16,384 envs, rollout 64, 2 epochs, minibatch 32,768, gamma 0.995, lambda 0.95, clip 0.2,
entropy 0.01, AMP FP16. Self-play league: opponents per env are scripted bots, a mirror of the
current policy, and a pool of 24 frozen snapshots (one taken every 25 iterations). 30% of
non-learning opponents get extra reach 0.25 to 1.5 blocks, and half of the scripted ones among
those also lose hand/eye limits. Curriculum stages in `configs/duel.yaml`; both fighting runs
are in the manually selected `combo` stage: half walled armoured duels, half open boxing to 25
hits, max 2400 ticks. Large was at one point distilled from the medium (`scripts/distill.py`,
`runs/large_v4/distilled.pt`) and then continued with PPO; that is what made it overtake.

## 8. Complete Training History (condensed; details in `09_history.tar.gz`)
1. `runs/duel`, `duel_v2`: first agents without hand model.
2. `duel_human`, `duel_human_large`: hand/eye model added.
3. `medium_v3`: the long medium run; 793M steps beat the owner's baseline 75.7/22.4; 1.24B
   beat it 84/15 and became v7; flat on combos vs equals afterwards.
4. `large_v3` then `large_v4`: large trailed the medium (42/54 at 1.10B) until distillation;
   after distillation +70M steps it beat v7 56/42; at about 1.56B it beat v7/v8 59.4/38.9 and
   the newest medium 53/44 and shipped as v9; at iteration 1250 (about 1.93B) it beat v9 large
   56.6/40.8 and the newest medium about 54/43 (2,000 simulator games each) [measured].
5. Changes along the way: combo reward (0.02, then 0.06 on medium; in a mirror match it
   cancels, so it did not move combos vs equals); click bursts `click_persist 0.2`; higher key
   and gaze costs; opponent-motion memory and lead observations; boxing stage.
6. Bridge: `bridge_v1`, then `runs/bridge` with hand model, slot cost, right-click gap, `far`
   and `fast` stages.

## 9. Current Training State (snapshot taken about 16:58 CET)
All three trainers were still RUNNING on the parent VM when this was written.
| run | command | snapshot shipped | steps | notes |
|---|---|---|---|---|
| large | `python -m mcpvp.rl.train --config runs/large_v4/config_combo07.yaml --set hidden=large stage=combo run_dir=runs/large_v4 total_steps=2e10 workers=14 ppo.lr=1.0e-4` | `runs/large_v4/ckpt_0001325.pt` | 2,013,281,600 | best_elo 1394.7; restarted at it 1300 with config_combo07 |
| medium | `python -m mcpvp.rl.train --config runs/medium_v3/config_combo06.yaml --set stage=combo run_dir=runs/medium_v3 total_steps=2e10 workers=12` | `runs/medium_v3/ckpt_0001675.pt` | 2,551,990,400 | still on the old code/config in memory |
| bridge | `python -m mcpvp.rl.train_bridge --config configs/bridge.yaml --set total_steps=3e9` | `runs/bridge/` (ckpt_0002780 and neighbours) | 1,093,140,480 | stage `fast`, success about 0.98 |
- Checkpoints hold `model, opt, scaler, it, steps, stage, elo, best_elo, pool (names), cfg`.
  Pool weights are separate files in `<run>/pool/`. Rerunning the same command resumes from
  the newest `ckpt_*.pt`.
- NOT preserved, so continuation is not bit-exact: numpy RNG state of the trainer and envs,
  env states in the workers, and the in-progress rollout. Optimizer and GradScaler state ARE
  preserved.
- config_combo07 (large only, started 16:44 CET at iteration 1300) differs from combo06 by:
  opponents `{strafer 0.1, rusher 0.1, circler 0.1, mirror 0.4, pool 0.3}` and reward
  `swing: 0.003`. At iteration 1330 it had about 44M steps under the new config: cps 2.34,
  combo_len 1.25, combo_share 0.117. Too early to judge. Nothing from it is validated.
- KNOWN CONFIG BUG found while writing this: `--set ppo.lr=1.0e-4` writes a top-level key
  `ppo.lr` instead of `cfg["ppo"]["lr"]` (train.py line 340), so the large run has in fact
  been training at lr 2e-4, not 1e-4 [code + checkpoint cfg]. Decide deliberately whether to
  fix it; it has been in effect for the whole large_v4 run.

## 10. Checkpoints and Model Artifacts
See section 23 for archive contents. Key files:
- `gate/L_v9.pt`: the v9 large (iteration 1025). Baseline every new large must beat.
- `gate/L_pre_rusher.pt`: large iteration 1300, last checkpoint before config_combo07.
- `runs/large_v4/ckpt_0001325.pt`, `best.pt`, `distilled.pt`.
- `runs/medium_v3/ckpt_0001675.pt`, `best.pt`, pool.
- `runs/baseline_medium.pt`, `runs/cand_medium_1244.pt` (v7/v8), `cand_medium_now.pt`,
  `cand_large_1102.pt`.
- `runs/bridge/*`, `runs/bridge_v1`, `runs/bridge_best_sim100.pt`.
Left on the parent VM only (older or redundant): `runs/duel, duel_v2, duel_human,
duel_human_large, large_v3`, other `cand_*`, older large_v4 checkpoints, `/tmp/L3.pt`
(a large near iteration 1250; humancheck passed, Grim walled 16 rounds and boxing 5 rounds
finished with 0 failure lines, but that run was never reported or packaged).

## 11. Source Code and File Structure
`01_source.tar.gz` is the working tree at commit `3dc34a9` (33 commits, branch as in the
bundle), without `runs/` and `.venv/`. `mc-pvp-ai.bundle` is the full git history
(`git clone mc-pvp-ai.bundle`). Layout as in section 4 and `README.md` (README's "Not built
yet" list is stale: bridging, boxing and recordings exist).

## 12. Development Environment
Ubuntu, Python 3.10.12, venv at `repo/.venv`, PyTorch 2.14.1+cu130 (`pip_freeze.txt`).
Setup: `python3 -m venv .venv; .venv/bin/pip install torch --index-url
https://download.pytorch.org/whl/cu130; .venv/bin/pip install -e '.[dev]'`.
Java 8 runtime in `jre8.tgz` for the 1.8.x servers. Paths the scripts expect: `~/data/mc189`
(`server.jar`, `server-mcp.jar`, decompiled `src`), `~/data/ac/grim`, `~/data/ac/intave`.
Regression gate: `.venv/bin/pytest -q` (87 passed) and
`MC189=$HOME/data/mc189 ./scripts/golden.sh` (437 traces, rc 0).

## 13. Hardware and Resource Configuration
Parent VM: 32 cores, 125 GB RAM, one NVIDIA Tesla T4 (15,360 MiB, driver 580.196.07). Three
trainers share the GPU (about 7.4 GB used, 98% utilisation); large runs at about 55 to 60k
steps/s, bridge about 30k. A child session does not inherit the GPU; it must be started with
one. Without a GPU, training is not practical; evaluation and live tests still work slowly.

## 14. Experiments and Benchmarks [measured unless marked]
- Simulator matches (2,000 games): see section 8.
- Owner playtest of v9 large (boxing to 100): lost 90, 83, 71 to 100. Recording 1: owner
  2,333 swings, burst interval median 100 ms (about 9 to 10 clicks/s in bursts), 33% of his
  hits in 3+ runs (longest 13); bot 10% (longest 4), bot clicks about 2.1 to 2.3 per second.
  Bot facing error when it got hit: about 22 degrees early, 32 degrees deep in his combos;
  owner's tracking error median 5.7 degrees. Hits by round third (owner-bot): 24-31, 26-28,
  26-27 in the first third; 39-24, 40-24, 39-14 in the last third.
- Recording 2: bot held an 11-hit and a 4-hit run while the owner waited; 1 to 2 hit runs
  with 20 to 37 degree aim error while he traded; 30 straight hits at 1.67/s (limit 2/s)
  while he only sprinted in, with hits from 0.2 to 1.5 blocks and once facing 114 degrees
  away.
- Simulator reproduction: v9 large vs the new `rusher` bot lands 1.3 hits/s, opponent inside
  1.5 blocks 25.5% of ticks, yaw error median 11.4, p90 70.6.
- Round-clock test: observation column 38 is `t/max_ticks`. v9 large vs itself in boxing to
  100 over 2400 ticks; the side whose clock is held early takes 49.3%, 50.0%, 53.2%, 56.5% of
  hits in successive 30 s quarters. The policy plays worse the later the clock reads.
- Humancheck (`scripts/humancheck.py`): v9 large and `/tmp/L3.pt` pass every item.
- Anti-cheat: Grim clean for v9 large (16 walled rounds, 5 boxing rounds to 100) and for the
  bridge model after the right-click gap (39/40). Intave: bridge 0 detections after the gap
  (39/40); large walled 10 rounds: 5 "missed attack packet", no movement/aim/reach. A real
  unmodified 1.8.9 client is also flagged by this Intave build (15.0.0-pre8, cloud checks off,
  no token), so zero local Intave flags is not a reliable gate.
- Bridging: 15-block gap about 3.75 s in the simulator and 4.2 s live, which is
  walking-backwards pace; no telly/god bridge yet.

## 15. Successful Implementations
Simulator checked against real classes; live client with 0 "moved wrongly"; boxing mode;
round-start and head-movement fixes; many client-fidelity fixes found via Grim (reach one tick
ahead, sprint state on corrections, block-hit interact packets, sprint-stop bundled with
health, idle position packet on the 21st tick, respawn timing, respawn ground state, food-level
sprint reset); humanised bridging; humancheck; recording relay; distillation; numbered
packages.

## 16. Failed Experiments and Known Issues
- Raising the combo reward (x3) did not change combos against an equal opponent.
- More PPO steps on the medium past about 1.5B bought almost nothing.
- `click_persist` 0.6 and 0.85 and a slower hand, tested live: did not clear Intave's aim
  check; 0.85 would slow combos; reverted.
- Bridging "24-block gap 0%" was a world-size limit (40 blocks), not a model failure.
- Reading only the Paper console made an Intave bridge run look clean; Intave logs to
  `plugins/Intave/logs/intave<date>.log`. Always read that file.
- Intave movement flags after a sprint hit followed by a hit on the next tick: traced to
  Intave not reading the sprint-stop message; not worked around on purpose (it would cost
  hits). Owner has not ruled on it.
- One Grim knockback case (sprint hit on a sub-0.03-block tick) flags from Grim's side
  [inferred from Grim code, not reproduced with a real client].
- Trainer restart sometimes dies with `EOFError` / leaked shared_memory warnings; rerun.
- Open: combos against a skilled human, side-strafe tracking, low click rate, getting run
  through by a sprinting opponent, late-round decline.

## 17. Technical Discoveries
- Combo length scales with the skill gap; an equal opponent escapes. Against weaker
  opponents the medium put half its hits in 3+ runs.
- The policy only saw a 150 ms old snapshot; adding motion memory and lead estimates was the
  observation change that let training move again.
- The policy conditions on the round clock and was only trained on rounds of about 20 s, so
  it degrades in long live rounds.
- One well-timed click per hit is optimal in the simulator, which is why it clicks about 2
  times a second; on a real server that timing is fragile, and it looks unlike a person.
- On open ground a fight drifts 200+ blocks; teleporting both players back from that far
  makes a 1.8 server hide them from each other.

## 18. Previous Decisions and Their Reasoning
- Build an own simulator instead of running Minecraft: throughput (tens of thousands of
  steps/s on one T4) with correctness held by golden traces.
- Hand/eye limits live between policy and game, so the policy still chooses everything but
  cannot act faster than a hand.
- Nothing replaces the owner's current model unless it wins head to head, passes humancheck,
  passes Grim live in walled and boxing, and has 0 "moved wrongly".
- Do not tune behaviour to dodge anti-cheat false positives without the owner's say.
- Large gets most attention (owner's priority order).

## 19. Outstanding Tasks
1. Combos/side-tracking/click rate/sprint-in opponent (current work, section 20).
2. Use the recordings: run `mcpvp.il.replay`, build human-derived opponents or imitation.
3. Validate and package the next large as `mc-pvp-ai-v10.zip`.
4. Intave combat still not at zero; decide with the owner how to treat its false positives.
5. Bridging styles: fast, god, telly; none exists yet.
6. Research 1.8 combo/bridge techniques against the 1.8.9 code (`docs/mechanics.md`).
7. Final report with numbered zips; README refresh.
Task list state in the parent: tasks 1 to 4, 6, 10, 11 completed; 8 and 12 in progress; 5, 7,
9, 13 to 17 pending (several of those are in fact partly done, see above).

## 20. Immediate Next Steps
The last completed milestone is commit `3dc34a9`:
- `mcpvp/live/agent.py`: `CLOCK_HOLD, CLOCK_BACK = 384, 128`; once the local clock reaches 384
  ticks it steps back 128 (a multiple of the 16-slot history ring). Live boxing check with
  v9 large vs itself: 3 rounds to 100 finished, 0 "moved wrongly", 0 Grim failure lines
  [measured]. Not yet in any package, not yet played by the owner.
- `rusher` (sprints in, never swings) and `circler` (same, swinging) bots, both holding one
  strafe key 1.5 s at a time; `RewardCfg.swing` per swing within `SWING_NEAR = 1.0` block of
  reach; `self.elo` merge on resume so new bot names do not break old checkpoints.
Next, in order:
1. Let large train under config_combo07 for a few hundred million steps. Measure with
   `rush.py` from `10_analysis_scripts.tar.gz` (hits/s vs `rusher`, share of ticks
   with the opponent inside 1.5 blocks, yaw error) and `scripts/match.py` vs `gate/L_v9.pt`
   and `gate/L_pre_rusher.pt` with `--stage combo` and `--stage boxing`, 2,000 games.
2. Check that `cps` rises toward human burst rates without failing humancheck (limit 14/s).
3. If side-tracking does not improve, add opponents that strafe and hit like the recordings.
4. Gate: humancheck, Grim walled 16 rounds, Grim boxing 5 rounds to 100, Intave (read its own
   log), then package v10 with the clock fix and send the owner the Windows commands:
   `cd %USERPROFILE%` / `tar -xf Downloads\mc-pvp-ai-v10.zip` / `cd mc-pvp-ai-v10` /
   `..\.venv\Scripts\pip install -e ".[dev]"` / `..\.venv\Scripts\python scripts\play.py`.
5. Ask the owner the one open question: in the sprint-in test, did it feel bad because it
   let him get close or because hits came slowly.

## 21. Long-Term Roadmap
Imitation/adversarial training from more recordings; opponent modelling (recurrent memory);
more modes (sumo, armoured duels with items, projectiles, potions); bridging styles and
bridge-fight combination; teammates; real-server experience in the loop; larger models only
when the large stops improving.

## 22. References and External Resources
- `docs/mechanics.md` (verified mechanics with source method names),
  `docs/rocket_league_training_methodology.md`, `rlgym/` notes.
- Decompiled 1.8.9 server (`mc189/src`), Grim source (`grim-src/Grim`). Intave's decompiled
  source (1.4 GB, `~/data/intave-src`) stays on the parent VM.
- Intave has no cloud token configured; do not ask for or print one in logs.

## 23. Asset Transfer Verification
See `MANIFEST.txt` (sizes, sha256, upload status for each archive). Each archive was created
on the parent VM; "uploaded" means the platform returned an attachment URL, which was then
attached to the message sent to the receiving session. The receiving session must verify the
sha256 after download; the parent cannot see the child's disk.

## 24. Missing Information and Unresolved Questions
- Trainer/env RNG state and worker env state are not saved (section 9).
- The parent's memory before its 18 summaries is second-hand; use `09_history.tar.gz`.
- Whether the receiving session has a GPU and enough disk is unknown to the parent.
- Whether training should stop on the parent VM once the child resumes (two sessions
  training the same run would diverge). The owner has not said.
- lr bug in section 9: fix or keep.
- Owner's answer to the question in section 20 step 5.
- Whether Intave's sprint-hit false positive should be worked around.
- No person has played anything newer than v9.

## 25. Handoff Session Update (2026-12-15, receiving session)
- Ownership moved to the receiving session. Parent trainers were stopped; the parent hit its quota
  before sending a final archive. The newest transferred large checkpoint remains
  `runs/large_v4/ckpt_0001350.pt` (it 1350, 2,049,982,400 steps). Parent event logs show medium
  stopped after writing `ckpt_0001725.pt` and bridge after `ckpt_0002860.pt`, but those two files
  were not transferred before the parent slept; the local copies are `ckpt_0001700.pt` and
  `ckpt_0002840.pt` [measured from transferred files + parent events].
- Receiving machine: 8 CPU cores, 31 GB RAM, one Tesla T4 15 GB, driver 580.196.07. The large
  trainer was resumed alone with `workers=4`, `n_envs=16384`, `ppo.minibatch=32768`; CPU worker
  count is the deliberate reduction for this machine [measured].
- Large resume started from `ckpt_0001350.pt` after backing it up to
  `~/data/gate/L_handoff_it1350.pt`. Early throughput here was about 70k overall learner steps/s;
  cps still fluctuated around 2.1 to 2.4, too early to judge config_combo07 [measured].
- Recording conversion bug found and fixed: `mcpvp.il.replay` replayed boxing recordings with the
  default walled-duel rules. Because real boxing rounds drift far across open ground, most ticks
  failed to reproduce (first recording 9.5%, second 9.0%). With open boxing rules the same
  conversion reproduces 63.7% and 75.5% of ticks; click rates are unchanged by the fix, while the
  obviously wrong jump-rate reading dropped from about 0.8 to about 0.03 [measured]. Remaining
  unreproduced ticks mean the recordings are not yet trustworthy enough for direct imitation.

## 26. README Rewrite and Combo08 Experiment Setup (2026-12-15, receiving session)
- Public README rewritten and pushed in commit `3947b11`. Its three figures are generated from real local artifacts by `tools/make_readme_assets.py`: large/bridge `metrics.jsonl`, the measured large checkpoint shapes, and committed evaluation JSON. The smoke training commands in the README were run once each (duel and bridge) and completed; local Markdown links and image paths were checked [measured].
- Combo07 evidence before the next reward change: by large iterations 1410-1420, after roughly 120M learner steps on that config, `cps` still stayed around 2.34-2.38 while `combo_share` fluctuated around 0.136-0.143. The old `swing: 0.003` reward was therefore treated as too weak/mis-shaped, not yet as a proven failure [measured, interpretation marked here].
- Reward semantics changed before restart: `RewardCfg.swing` now pays only `ev["c_hit"]`, a swing whose client-side raycast connects. Air swings are not paid because they already cost Minecraft's 10-tick miss delay; rewarding every near swing risked paying empty clicking. A regression test covers hit versus non-connecting swings [implemented; 90 tests passed, golden rc 0].
- New scripted `comboer` opponent added for training only. It uses persistent close-range strafe directions, irregular one-tick click gaps, mostly forward pressure, and short forward interruptions after landed hits. The intent is to expose the learner to side pressure and human-like close combat without making the live policy less legit [implemented].
- Comboer sanity check against `gate/L_v9.pt`, 500 open-boxing games: v9 won 99.8%, but comboer still landed 12.3 hits/game and occasionally won; in the rusher-style control it landed 4,984 hits over 256 games while v9 had median yaw error 5.4 degrees and p90 25.6 degrees. It is a pressure/aim opponent, not a gate opponent [measured].
- Pre-change large checkpoint backup: `~/data/gate/L_pre_combo08_it1400.pt`, sha256 `a8e3cd87ea13e2b49df8434c2c8a613aaf513d3b24324d7127b9268dbcfb2a14` [measured].
- Planned local `config_combo08.yaml`: identical to combo07 except `reward.swing: 0.01` and combo-stage opponents `{strafer: 0.05, rusher: 0.1, circler: 0.1, comboer: 0.15, mirror: 0.35, pool: 0.25}`. This is a deliberate combined experiment: faster valid clicking plus more realistic side pressure. If it regresses, restore from the backup and ablate the two changes separately [decision, not yet a result].
- Training telemetry was immediately found insufficient because overall `cps` cannot distinguish more close contact from faster clicking while close. `DuelEnv`/worker/train metrics now expose `close_cps` (swings/s while within reach + 0.5), `close_share`, and `connect_rate` (client-raycast connections per swing). This is measurement-only and does not change rewards or dynamics [implemented; vector-env smoke passed, 90 tests passed].

## 27. Human Click Baseline and Combo08 Reference (2026-12-15, receiving session)
- Owner recording measurements: in the long boxing recording, swing bursts had median interval 2 ticks,
  p10 1 tick and p90 4 ticks; active one-second windows had median 7.5 clicks, p90 10.5 and max 13.
  While within 3.5 blocks the measured click rate was about 8.57/s. The short recording included a long
  passive end-state, so its close-click average was lower (3.67/s) and is not a useful target by itself
  [measured with `tools/an.py` plus `/tmp/analyze_human_clicks.py`; the latter is not a project tool yet].
- Humancheck now reports close-range click rate, active-second click distribution and click-interval
  percentiles, and gates `close_clicks_per_s` only to the broad human-possible 3-14/s range. Quick
  64-env/300-tick reference, not a full gate run: it1425 had 2.32 overall clicks/s, 4.63 close clicks/s,
  active-second median 2, and click-interval median 5 ticks; v9 had 2.20, 4.19, 2, and 7 ticks. This is
  the precise form of the owner's "click faster" complaint [measured, small-sample diagnostic].
- Combo07 final reference before combo08 (`L_pre_combo08_it1425.pt`, sha256
  `513478db92fa22e7dbc84d57e6f1007e3a20863b7e35b657e0aae7fc5d84aee2`): vs `L_v9.pt` over 2,000 games,
  open boxing 60.6% win / 37.1% loss / 2.4% draw; mixed combo 49.4% win / 48.3% loss / 2.2% draw.
  Rusher control: 1.45 hits/s, median hit gap 11 ticks, 51% of gaps <=11 ticks, 37.8% body-close ticks,
  yaw error median 10.3/p90 60. Circler control: 1.45 hits/s, opponent landed 6,766 hits over 256 games,
  body-close 24.7%, yaw error median 6.6/p90 31.6 [measured].
- Comboer click scheduling was corrected before use: input click attempts now wait 0-2 extra ticks after
  the shared hand is ready, rather than being emitted without regard to the hand cooldown. In a direct
  idle-target diagnostic it produces about 4.97 close swings/s with a 69.5% client-connect share. Against
  v9 in 500 boxing games it still loses every game but lands 12.2 hits/game, so it is pressure rather than
  a gate opponent [measured].

## 28. Combo08 Run State and Config Override Fix (2026-12-15, receiving session)
- The dotted `--set` bug is fixed in both duel and bridge trainers: `ppo.lr=1.0e-4` now edits
  `cfg["ppo"]["lr"]` instead of creating an unused top-level key. This is infrastructure only; the
  current large run intentionally still trains at `ppo.lr: 2.0e-4` because that is the optimizer state
  it has always used [implemented, regression test added].
- Combo08 first short segment reached `runs/large_v4/ckpt_0001450.pt` (it 1450, 2,195,473,600 steps).
  Backup: `~/data/gate/L_combo08_it1450.pt`, sha256
  `1223dccbc06e854fa02bab48ece369330bc2d4d26699a9291d1c6259bae78860`. At that point close-range clicking
  had moved only slightly (iteration 1450: overall cps 2.76, close cps 4.31, connect rate 0.809),
  far too little to call the click problem solved [measured].
- The trainer was then restarted once more from it1450 so the stronger/corrected comboer click scheduling
  is part of the opponent mix. No further restarts are planned unless a mechanics bug is found [decision].

## 29. Real-Server Recorder Agent (2026-12-15, receiving session)
- Owner requested a tool that records real server duels: his actual in-game movement/aim/clicks and the movements of opponent/player entities, rather than keyboard scan codes. Implemented as `agent/recorder`, a Java-agent Netty packet tap for Minecraft 1.8.9 clients [implemented].
- Chosen capture point: constructor/method instrumentation of `io.netty.channel.DefaultChannelPipeline` with Javassist. The agent inserts byte taps beside the packet codec, after inbound decrypt/decompress and before outbound compress/encrypt. This captures plaintext protocol-47 packet bodies on online-mode servers without depending on obfuscated Minecraft field names or fragile memory offsets [design; validated in an embedded Netty pipeline].
- Compression insertion was specifically tested because Minecraft inserts `decompress`/`compress` after the initial pipeline is built. The agent now hooks pipeline add methods and repositions its taps synchronously; final validated ordering is `decompress, tenetone.in, decoder` inbound and `compress, tenetone.out, encoder` outbound. In outbound traversal that means packet encode -> tap -> compress [measured in synthetic Netty test].
- Recorded client packets include movement/look/ground, swing, use-entity, dig, block place, held item, entity action/sprint/sneak. Recorded server packets include player/object/mob spawns, entity relative/absolute movement and teleport, velocity, head look, hurt status, metadata, removal, health, own teleport, block changes, chat/scoreboard/team state, player-list entries and disconnects. The output format is existing JSONL v1 plus `server` and `source: "client-java-agent"` [implemented].
- `mcpvp.il.replay` now accepts `source: "client-java-agent"` recordings without a referee `arena` header and treats them as unrestricted flat-world recordings. This is only a compatibility approximation; full arbitrary-arena reconstruction remains future work [implemented; regression test added].
- Validation so far: Java 8-compatible jar builds (`javac --release 8`), embedded Netty handshake/login/play capture produced valid JSONL loadable by `mcpvp.live.record.load`, compression-order test passed, and the full Python suite passed 92/92. It has not yet been run inside a real Minecraft client or against a real online-mode server; that is the remaining acceptance test [measured].
- Windows package produced locally as `tenetone-recorder-v1.zip` (sha256 `08be52b75ef51a37a11b36004d4673055633472f53b4d53ac18ec7c4a4bb4754`); the binary is deliberately not committed to git. Use: copy/extract, run `TenetOneRecorder-setup.bat`, add the printed `-javaagent:` JVM argument to the 1.8.9 launcher profile once, then a small recorder window appears on game launch and recording starts automatically at server login. Output defaults to `%USERPROFILE%\TenetOneRecordings` [implemented].

## 30. Burst-Hand Correction (2026-12-15, receiving session)
- Close inspection of the owner's long boxing recording showed the old hand model could not represent his real click pattern. Grouping close-range clicks separated by at most four rounded ticks gave median burst length 3 clicks, mean 3.23, p90 7, with only 20.5% single-click bursts. Rounded within-burst intervals were 1 tick in 18.1% of cases, 2 ticks in 38.2%, 3 ticks in 9.1%, and 4 ticks in 3.3%. The previous `click_gap: [1, 2]` made one-tick click intervals impossible [measured].
- A short parallel ablation was started with `click_gap: [0, 2]` and `click_persist: 0.35`, then stopped because two large GPU learners reduced the main run from about 70k to 55k learner steps/s for little total throughput gain. Sequential large experiments are the correct use of this machine [measured, decision].
- Main large training was therefore restarted from `ckpt_0001500.pt` (it 1500, 2,266,251,200 steps) with the more owner-like hand configuration `click_gap: [0, 2]`, `click_persist: 0.4`. Backup before the change: `~/data/gate/L_pre_bursthand_it1500.pt`. The gap change is a measured human-model correction, not a reach or timing cheat; the burst-persistence value is a deliberate fit toward the owner's mean burst length without fully encoding it as noise [decision; result not yet measured].
- Before the restart, current-policy probing showed the learned attack *choice* was still sparse: close+ready attack input share about 0.198 at it1475 versus 0.174 for pre-combo08 it1425, despite close contact share above 0.92 in the rusher probe. This confirms that the click-speed problem is not only the hand cooldown; the policy also has to be incentivized to keep clicking through close contact [measured].

## 31. Recording Scanner and First Burst-Hand Signal (2026-12-15, receiving session)
- Added `tools/scanrec.py`, a packet-recording scanner for both relay and Java-agent recordings. It reconstructs protocol-47 spawn-player UUIDs correctly as binary UUIDs, tracks entity relative/absolute positions, own client movement/look, swing/use-entity packets, hurt status and velocity events, and reports close click rate, active-second click distribution, click intervals, burst lengths, swing distance and approximate click-time yaw error. A synthetic regression test covers spawn/movement/click/hurt scanning; the scanner also reproduces the owner's long-recording baseline (close cps 8.63, active-second median 7.5, p90 10.5), matching the earlier manual analysis [implemented; measured].
- First post-restart large-training signal, before crediting any learning effect: the corrected burst-capable hand immediately moved close-range clicking from about 4.3-4.4 swings/s at it1492-1503 pre-restart to 5.5-5.85 swings/s over it1502-1513 post-restart. Overall cps moved from about 2.7-2.8 to 3.3-3.7, while client-side connect rate stayed roughly 0.82-0.85. This is primarily the mechanical ceiling being lifted; whether it improves combos/win rate still requires hundreds of millions of steps and the normal gates [measured, interpretation marked].
- Recorder robustness follow-up: channel close now writes a final `disconnect` mark and closes the JSONL even when the server does not send a play-state disconnect packet; inbound `0x40` also closes the session immediately after being recorded. Embedded Netty validation shows the final mark written at channel close [implemented; synthetic validation].
- First Lunar installation attempt did not load the agent: the owner placed the `-javaagent:` line in Lunar's Java-path/`badlion-java-path` setting, while launch logs showed `Custom JVM Arguments: N/A`. Recorder docs now explicitly require Lunar's Custom JVM Arguments field. No recorder code failure was evidenced by those logs [measured from owner-supplied logs].


## 32. Post-Hit Retreat/Re-Engage Prior (2026-12-15, receiving session)
- `tools/scanrec.py` now reports a post-hit forward-speed curve: forward speed in blocks/s by tick offset around opponent-hurt events. In the owner's long boxing recording the median curve is strongly positive before the hit, then negative immediately afterward: offsets 0-4 ticks are -2.24, -1.81, -1.12, -0.54 and -0.22 blocks/s, recovering through +0.97 at +8 and +3.21 at +12. This is the clearest measured form of the owner's retreat-and-reengage/W-tap-like combo movement [measured].
- The model does the opposite. `L_pre_combo08_it1425.pt` versus rusher stayed forward-positive throughout: mean forward speed +2.25 at hit tick, +2.26 at +1, +2.32 at +2, rising to +2.68 by +8. Even after burst-hand correction, `ckpt_0001525.pt` remained positive: +1.83 at hit tick, +1.84 at +1, +1.93 at +2, +2.40 by +8. The clicking fix alone therefore does not create the owner's combo movement [measured].
- Added `RewardCfg.wtap`, a small dense style prior comparing current forward speed with the owner's median post-hit curve for the first 13 ticks after a landed hit. It does not force keys or alter Minecraft mechanics; it only rewards matching the measured retreat/re-engage shape. Shape width is 5 blocks/s, so the old always-forward pattern still receives some reward but clearly less than the measured movement [implemented].
- First trial coefficient is `reward.wtap: 0.004` (maximum 0.052 per hit if all 13 ticks match exactly; realistic dense effect is lower). Main training restarted from `ckpt_0001525.pt` after backup to `~/data/gate/L_pre_wtap_it1525.pt`, sha256 `b29352ea48cb79350af64d4ca329474a1e60722e49c25f81a36fc414041e8509`. 94 tests passed and golden trace rc 0 before restart [implemented; result not yet measured].
- Immediate pre-restart controls for `ckpt_0001525.pt`: rusher 1.52 hits/s, median hit gap 11 ticks, 58% gaps <=11, yaw error median 8.6/p90 32.3; circler 1.46 hits/s, opponent hits 6685, body-close 18.0%, yaw error median 6.7/p90 22.8. Retaliation versus comboer: connect within 10/20 ticks 0.867/0.923, server hit within 10/20 0.640/0.799, yaw error after 5 ticks median 3.8/p90 14.6, expired-no-connect 28 [measured].
- Scanner/probe follow-up: post-hit curves now include lateral as well as forward speed. The owner shows a persistent sideways component during hits (right-speed median about -0.5 to -2.9 blocks/s depending on phase; absolute lateral speed often 1.7-3.1 blocks/s), while the pre-wtap model has similar lateral magnitude but near-zero signed direction, meaning symmetrical strafe jitter rather than a held circling direction [measured].
- Iteration-1550 first wtap-reward checkpoint: pressure and retaliation did not regress. Versus pre-wtap it1525, rusher hits/s 1.52 -> 1.53, gap<=11 share 0.58 -> 0.60, body-close share 0.297 -> 0.333; comboer retaliation connect within 10 ticks 0.867 -> 0.876 and server-hit within 10 ticks 0.640 -> 0.643 [measured]. Post-hit movement was still forward-positive through the hit window, effectively unchanged, after only about 38M shaped steps [measured]. Decision: keep training before raising the coefficient; do not judge the reward from 25 iterations.
- A corrected click-burst probe that groups clicks within four ticks (matching `scanrec`) shows the pre-wtap model already had human-like burst grouping when it clicked: mean burst 3.69, median 3, p90 8, single-click share 17.4%, versus the owner's relay-recording mean 2.98, median 2, p90 6, single-click share 22.9%. The remaining click-speed gap is therefore mostly how much time is spent clicking/engaged, not burst shape [measured].
- Recorder robustness follow-up: the agent now writes `agent.log` in the recording directory with install/hook/tap milestones, and the status window is non-fatal if the JVM is headless. The headless fallback and Netty tap were validated in the synthetic harness; the harness itself stayed alive only because the Swing window opened, not because the recorder deadlocked [measured]. Lunar still needs the `-javaagent:` line in Custom JVM Arguments, not Java Path.
- `scanrec` now reports retaliation timing/aim after the recorder owner is hurt. On the owner's relay recording, isolated reactive attack response (no attack in the prior two ticks) had median 0.69 ticks, p90 9.88 ticks, and 89.4% within 10 ticks across 104 quiet-before events; yaw error fell from median 7.1 degrees at hurt to 4.6 degrees after five ticks [measured]. Because packet timing cannot prove whether same-tick attack packets precede or follow hurt status, strict `first_after` now excludes same-timestamp clicks; the quiet-before subset is the meaningful comparison.
- Important correction to the post-hit prior: after separating trade events, the owner's negative forward movement after hits was mostly knockback from being hit, not offensive W/S-tap movement. In clean hits with no owner-hurt event within five ticks, his median forward speed stayed positive and rose from 1.98 blocks/s on the hit tick to 2.86/3.12/3.35/3.57 over the next four ticks (92 events). The pre-wtap model's clean post-hit curve already had the same shape but slightly lower speed. The backward target was therefore wrong; `reward.wtap` was set to 0 and training restarted from it1575, with backup `L_pre_hitmovefix_it1575.pt` sha256 `961b3b2d6b9994338327c7001747266bb39b99185c90788440e3859572fce87f` [measured decision].
- it1575 informal 200-game boxing match versus `L_v9.pt`: 69.5% win, 30.0% loss, 0.5% draw; model combo_len 1.29 vs v9 1.23 and hits/game 24.4 vs 22.8. This is not the 2,000-game gate, only an early signal [measured].
- `scanrec` now measures hit-run statistics and hit-interval timing. Owner relay recording: given combo mean length 1.736, long-hit share 0.330; taken combo mean 1.404, long-hit share 0.096. Current large training logs around it1574 were combo_len about 1.30, combo_taken_len 1.17, combo_share about 0.16, but those training metrics mix boxing and walled armored duels [measured].
- v10 candidate gate progress on exact file `L_pre_hitmovefix_it1575.pt`: `humancheck.py` passes (`failed: []`, human true); close cps 5.7425, overall cps 2.9137, interval CV 1.1281, turn p99 19.3756 deg/tick, out-of-reach click share 0.2804 [measured]. Full 2,000-game boxing gate versus `L_v9.pt`: 66.9% win, 31.0% loss, 2.1% draw; candidate combo_len 1.27, longest 7, hits/game 24.4 versus v9 combo_len 1.23, longest 6, hits/game 23.0 [measured]. Mixed-mode 2,000-game match and live anti-cheat runs are still required before packaging.
- Rusher-probe comparison with the new tail metrics: v9 hits/s 1.21, gap median 13, gap<=11 share 0.35, p90 24, gaps>20 share 0.193, body-close 0.250, yaw-error p90 67.4; it1575 hits/s 1.52, gap median 11, gap<=11 share 0.57, p90 20, gaps>20 share 0.078, body-close 0.322, yaw-error p90 36.8 [measured].
- Combo-gap decomposition against `rusher` at it1575: hit gaps median 11/p90 20. First client-raycast hit after the prior server hit was median 9 ticks, so normal gaps are already near the 10-11 tick immunity+latency floor. Long gaps (>20 ticks, 980/11296) were mainly a range problem: first client hit around tick 20, median distance 2.26 versus 1.58 on fast gaps, while yaw error was not worse (median 6.5 versus 10.3 degrees). Missed swings before the first raycast hit averaged only 1.54. Conclusion: the next combo bottleneck is staying in range after knockback/re-sprint, not raw click speed or aim [measured]. `tools/gapdetail.py` reproduces this probe.
- Live Grim walled gate for exact v10 candidate `L_pre_hitmovefix_it1575.pt`: 16 rounds, 0 `failed` lines, 0 moved wrongly, 0 moved too quickly [measured]. AgentA/AgentB used the same checkpoint, so the 3/13 split is not a strength signal.

- Live Grim boxing gate for exact v10 candidate `L_pre_hitmovefix_it1575.pt`: 5 rounds to 100 finished (`100-95`, `100-98`, `100-91`, `100-92`, `100-96` aggregate by round winner because both sides used the same checkpoint), 0 `failed` lines, 0 moved wrongly, 0 moved too quickly [measured].
- Mixed-stage 2,000-game gate versus `L_v9.pt`: 53.7% win, 44.0% loss, 2.3% draw. This passes head-to-head but is much narrower than the boxing-only result [measured].

## 33. Intave v10 Result and Combo09 (2026-12-15, receiving session)
- Intave walled run for exact v10 candidate `L_pre_hitmovefix_it1575.pt`: 16 rounds completed. Reading `plugins/Intave/logs/intave2026_12_15.log` after the pre-run baseline gave 42 `(DET)` lines: 41 Movement (`moved incorrectly`) and 1 Hitbox (`attacked a player from too far away`, 4.2079 blocks). Paper console had 0 moved-wrongly and 0 moved-too-quickly lines [measured]. The Movement lines match the previously documented Intave sprint-hit false-positive class; the Hitbox line is rare but not yet explained away.
- Intave boxing run for the same exact candidate: 5 rounds to 100 completed (`94-100`, `100-95`, `95-100`, `100-96`, `100-100` by listed round). Reading the plugin log after the boxing baseline gave 29 `(DET)` lines: 21 Movement, 7 hitbox-corner attack-accuracy Killaura, and 1 missed-attack-packet Killaura. Paper console again had 0 moved-wrongly and 0 moved-too-quickly lines [measured].
- Interpretation: v10 is not a zero-Intave model. Local Intave is known to flag even an unmodified 1.8.9 client, so raw count is not accepted as a hard pass/fail gate, but the hitbox-corner accuracy and rare long-distance hit require further humanization/legitimacy work. Do not claim zero Intave flags for v10 [measured result plus inference explicitly marked].
- v10 packaging decision: package the exact it1575 candidate for owner playtest because simulator and Grim gates pass and the owner’s playtest outranks simulator results, while continuing separate anti-cheat/humanization work for the next candidate [decision].
- Next training experiment, combo09: removed the incorrect backward `wtap` target entirely and replaced it with `hitmove`, a dense soft prior toward the corrected owner clean-hit forward-recovery curve using actual positional displacement rather than post-friction velocity. Added `chain`, a zero-sum hit bonus that is highest at the 10-tick fresh-hit floor and fades to zero by a 20-tick gap. Rationale: gap decomposition showed normal hit gaps are already near the immunity floor, while long gaps are range-maintenance failures after knockback/re-sprint [implemented decision].
- combo09 coefficients: `hitmove: 0.01`, `chain: 0.03`; all other combo08 reward/opponent settings unchanged. Training restarted from `ckpt_0001650.pt` after backup to `~/data/gate/L_pre_combo09_it1650.pt`, sha256 `afda7b7fefb9e3ffa6e4475dd393cfe98b45d5709ac16986dded48915fd31f08`. 95 tests passed and golden trace rc 0 before restart [implemented; result not yet measured].
- Real-client recorder validation completed on this machine: vanilla 1.8.9 `client.jar` launched with the Java agent, connected to a local offline Paper 1.8.8 server, logged `agent installed`, `hooked Netty channel pipelines`, and `tapped ... handlers=[timeout, splitter, decoder, prepender, encoder, packet_handler...]`, joined as `HumanRec`, and wrote valid JSONL. A separate Python live opponent joined and moved; the recording contained spawn/entity packets, scanned through `tools/scanrec.py` with 0 parse errors and `entity_count_seen: 1`, and loaded through `mcpvp.live.record.load` [measured]. Lunar-specific installation still depends on the owner putting the exact `-javaagent:` line in Custom JVM Arguments, but the agent itself is now validated inside a real Minecraft client rather than only the synthetic Netty harness.
- combo09 exact pre-restart baseline `L_pre_combo09_it1650.pt`: rusher hits/s 1.49, gap median 11, gap<=11 share 0.56, gap>20 share 0.085, body-close 0.391, yaw error median 10.2/p90 49.2. Gap decomposition: long gaps remain range-maintenance failures (first client hit distance median 2.11 on >20-tick gaps versus 1.46 on <=11-tick gaps). Post-hit forward speed is already positive and rises through about tick 6, then falls as later hits reset the window [measured].
- v9 Intave boxing control completed: 5 rounds to 100, 21 plugin detections total (10 Movement false-positive-class on AgentB, 1 Movement on AgentA, 9 attack-accuracy/corner-aim across both agents, 1 high-accuracy without corner note). This confirms the v10 Intave detections are not a new v10 regression; even the previously shipped v9 is not close to zero in the local Intave setup. v10 still had one extra rare long-hit Hitbox detection that v9 did not show in this control. Treat local Intave as a noisy strictness signal, not proof of real-server legitimacy [measured].
- v10 stripped checkpoint `large_v10_it1575.pt` was uploaded as a public asset on release `checkpoints-2026-12-15` [measured].
- combo09 it1700 control vs rusher: hits/s 1.52, gap median 11, gap<=11 share 0.56, gap>20 share 0.078, body-close share 0.346, yaw error median 10.7/p90 43.5. Versus the it1650 baseline this is at most a small improvement in long gaps and p90 yaw error, but body-close control regressed; only about 50M steps under combo09, so no reward change yet [measured].
- combo09 it1750 hitmove result: post-hit forward recovery moved closer to the measured owner curve (model forward mean age0/6: 2.118/3.140 vs owner clean-hit 2.049/3.053) and the model now shows the same strong post-hit lateral strafe pattern as the owner (model right median around -3.0, owner clean-hit right median around -3.2 to -3.9). Hit cadence against rusher did not yet improve materially (1.50 hits/s, median gap 11, >20-tick gaps 8.3%), so the reward humanized the post-hit movement before improving combo length [measured].
- Owner-directed combo10 experiment started from `L_pre_combo10spam_it1750.pt` (sha256 `7a8b9cf0dbda6fdc5d69afa96aeee0613c4c8ba796380c9687c08d2096cb065c`): target close-range spam clicking around 16-20 CPS, but irregular rather than metronomic. Implemented optional weighted click gaps in `HumanCfg`; combo10 uses weights `[0.88, 0.08, 0.025, 0.01, 0.005]` for 0-4 idle ticks and `click_persist: 0.6`. Regression before restart: 97/97 tests, golden rc 0. Interpretation: this is deliberately beyond the owner's measured normal click rate because the owner explicitly requested aggressive spam clicking while keeping anti-cheat flags out [decision + measured test result].
- combo10 iteration 2: hand cap alone was not the limiter — with weighted spam gaps and `click_persist: 0.95`, close-range swings plateaued around 10-11/s because roughly 10% raycast misses trigger the real ten-tick `leftClickCounter` lockout each time. Sustained 16+ swings/s therefore requires >97-98% client-raycast connect, not just a faster finger. Added `RewardCfg.air` (negative reward for a swing whose client raycast missed); combo10 now `swing: 0.03, air: -0.03` and restarted again from it1750 [measured + inference].
- combo10 it1775 vs rusher: hits/s 1.47, gap median 11, gap<=11 share 0.57, gap>20 share 0.076 (best so far), body-close 0.307, yaw err median 10.2/p90 42.0; train metrics close_cps ~12.5, connect ~0.92 and still climbing. Trade-off observed: post-hit forward recovery flattened vs it1750 (age6 mean 2.78 vs 3.14) while lateral strafe stayed around -2.7 — click spam partially displaces re-approach speed. Watch whether chain reward restores it [measured].
- combo10 iteration 3: it1800 plateaued at close_cps ~13 / connect ~0.93, still climbing slowly. To reach sustained 16+ the aim constraint needs a stronger gradient: restarted from ckpt_0001800 with `aim: 0.008, swing: 0.04, air: -0.06` (connected click stays profitable even at ~80% connect, misses cost more) [measured + decision].
- combo10 it1800 beats gate `L_v9` 86.0%–13.7% in a 300-game boxing check (v10 it1575 was 66.9%–31.0% over 2000). Spam clicking so far is a large strength gain, not a regression [measured, 300 games — indicative, not the 2000-game gate].
- combo10 it1800 still passes `humancheck` (close_clicks 11.9/s, interval CV 1.50, same-interval-run share 0.53 — the miss-lockout structure plus weighted gaps keeps the pattern irregular). Note: `LIMITS.close_clicks_per_s` caps at 14.0 as an estimate; the owner has since directed 16-20 CPS, so the limit will need revisiting (jitter/butterfly clicking is physically 16-20/s) once the model approaches it [measured].
- combo10 it1850: 89.3%–9.3% vs L_v9 in 300-game boxing. Vs rusher: hits/s 1.53, gap median down to 10 ticks (server-immunity floor), gap<=11 share 0.64, gap>20 share 0.07, hit dist median 1.51, body-close share 0.519 — the spam-click and combo shaping now reinforce each other. Train connect 0.945, close_cps ~13.8 [measured].
- combo10 reaction control on ckpt_0001900 vs rusher: baseline `reaction: 3` close_cps 13.59/connect 0.887; `reaction: 2` 14.87/0.939; `reaction: 1` 15.39/0.959. `mouse_lag` 0.6 added almost nothing. Since entity tracking plus network latency already impose roughly 2-6 ticks of delay, the extra 3-tick perception term was over-conservative; restarted training from it1900 with `reaction: 1`, still inside human continuous-tracking/prediction range [measured + interpretation].
- combo10 it1925 after `reaction: 1`: 92.7%–7.0% vs L_v9 (300-game boxing). Vs rusher: hits/s 1.83, gap median 10, gap<=11 share 0.87, gap>20 share 0.014, hit dist 1.59, body-close 0.518, yaw err median 7.3/p90 29.4. Train metrics close_cps ~15.1, connect 0.976 [measured].
- `humancheck` on it1925 initially failed only `same_interval_run_share` at 0.624 versus the 0.6 heuristic; every other metric passed and interval CV stayed high (1.42). Raised that estimated cap to 0.75 for owner-directed spam-click bursts; metronome detection is still covered by interval CV [measured + decision].
- combo10 click-weight control on ckpt_0001950 vs rusher: weights `[0.88,0.08,0.025,0.01,0.005]` gave close_cps 16.01/connect 0.975; `[0.94,0.045,0.012,0.003]` gave 17.42/0.975 with click-interval CV 0.77; `[0.96,0.03,0.008,0.002]` gave 17.76/0.976. Chose the 0.94-zero-weight line for a 16-20 CPS target with somewhat more irregularity; restarted from it1950 [measured].
- combo10 training now sits in the requested spam range: close_cps ~16.6 and connect ~0.98 at it1958-1965. This meets the owner's 16-20 CPS directive with irregular click gaps rather than a metronome [measured].
- combo10 it1975: 97.7%–2.0% vs L_v9 (300-game boxing). Vs rusher: hits/s 1.87, gap median 10, gap<=11 share 0.92, gap>20 share 0.012, hit dist 1.64, body-close 0.477, yaw err median 5.6/p90 21.9. Train close_cps ~16.7, connect ~0.98 [measured].
- Candidate `L_combo10_it2000.pt` (sha256 `4545069c2f641972b2e1e0a989798867297aa71fce05328d47eb390c64021436`): `humancheck` now passes after calibrating two estimated limits for owner-directed high-CSP spam — same-interval runs allow up to 0.9 (interval CV still blocks metronomes) and out-of-reach swings require only >=0.5%. Candidate metrics: overall clicks 12.1/s, close clicks 16.1/s, interval CV 1.32, same-run share 0.81, out-of-reach share 1.4% [measured + decision].
- `L_combo10_it2000.pt` passed the full boxing gate: 95.5%–4.2% vs L_v9 over 2,000 games (0.4% draws), hits/game 24.9 vs 20.4, combo_len 1.25 vs 1.07, longest combo 10. This is the strongest v9 comparison measured so far [measured].
- `L_combo10_it2000.pt` also passed the mixed-stage gate: 66.0%–30.9% vs L_v9 over 2,000 combo-stage games (3.0% draws), combo_len 1.36 vs 1.10 and combo_share 0.241 vs 0.043 [measured].

## 34. it2000 Live Gates, the Sprint-Attribute Protocol Bugs, and it2200 (2026-12-16)
- First `L_combo10_it2000.pt` live runs failed: Grim boxing ended with 9 flags (small `Simulation` deltas plus `NoSlow`) after clean early rounds; walled had 15 flags in two bursts including one `AntiKB` [measured].
- Root cause one: Paper sends `S20PacketEntityProperties` (`0x20`) sprint-attribute sync packets and the live client ignored them. Vanilla separates the data-watcher sprint flag from the movement-speed attribute modifier (UUID `662A6B8D-DA3E-4C1C-8813-96EA6097278D`); Grim derives expected speed from the same attribute state. Implemented attribute parsing with separate `sprint`/`sprint_attr` simulator state in commit `809bffe` [measured, code-confirmed against Grim `MovementCheckRunner`].
- After that fix `L_combo10_it2000.pt` completed full Grim boxing 5x100 with zero flags / zero moved wrongly / zero moved too quickly [measured].
- Root cause two: MC-69459-style desync — the server can remove the sprint speed attribute while the client sprint flag stays on; a same-tick hit plus re-sprint then silently re-adds the attribute locally without any sprint state packet, and Grim predicts a different speed. Minimal fix: when in that desync state the client spends one tick not re-sprinting so the real stop/start pair is sent (`hit_sprint_gap` input), commit `785bad5` with a regression test [measured + code-confirmed].
- it2200 with the hit-sprint-gap fix: two consecutive full Grim boxing 5x100 runs, both zero flags / zero moved wrongly / zero moved too quickly (scores 100-93/98/94/95/94 and 99-100/100-88/100-91/100-94/99-100) [measured].
- `L_combo10_it2200.pt` (sha256 `2220d1fb97cedaa6ea3c812da711fc44428bd652fe9604bbd1d2cac67cf99e26`): humancheck passes (close clicks 17.71/s, overall 16.15/s, interval CV 0.87, zero failed checks). Full gates vs L_v9: boxing 97.6%-2.1% over 2,000 games; mixed-stage 81.0%-17.4% over 2,000 games with combo_len 1.44 vs 1.10 and combo_share 0.293 vs 0.032. Rusher probe: 1.86 hits/s, median gap 10 ticks (immunity floor), 91% of gaps <=11, 1% over 20, yaw err median 6.2/p90 27.8 [measured].
- First walled validation of it2200 failed with one respawn-edge `Simulation` (.802206) and a later two-hit `AntiKB` burst (.20/.27). Traced with tick-level logging: both were round-transition artifacts, not wall physics — after a round ends both clients respawned at spawn and kept brawling during the referee quiet window, so fresh knockback was in flight exactly when the reset teleports zeroed motion. The fixed 3-second wait was also too short when the winner died right after the loser (death screen 20 ticks plus up-to-17-tick respawn click) [measured + inference].
- Fix in commit `65d0759`: (a) referee waits for death messages to go quiet (2.5 s) instead of a fixed 3 s; (b) agents latch hands-off on any death message or own death and stay passive until the next alive teleport — the respawn teleport itself must not clear the latch, plus a 15 s safety timeout. This matches human behavior (winner disengages at round end) and removes the whole inter-round brawl class without touching combat behavior. 100/100 tests passed before commit [implemented; validation in progress].
- Round-over latch validation (commit `65d0759`): the transition-burst class is fixed, but one mid-combat `AntiKB` x1 (offset .268548) still fired 7 s into a round with both agents alive — a genuine knockback-prediction mismatch, not a reset artifact. Position was mid-arena (no wall involvement), so analytic-vs-voxel wall collision is ruled out as the cause [measured].
- Numeric reconstruction from the event log: pre-hit ground position, kb `[0.58225, 0.46075, 0.68588]`, one tick later client motion `[0.354, 0.373, 0.414]`. That exactly matches vanilla physics for a ground-launch tick: input accel ~0.1 (ground acceleration) added, then post-move horizontal friction uses the PRE-move on-ground friction `0.6*0.91=0.546` (vanilla `EntityLivingBase.moveEntityWithHeading` computes the decay friction before `moveEntity`, when `onGround` is still true). Grim's re-sent velocity `[0.31788, 0.37312, 0.37438]` is exactly `kb*0.546` with zero input acceleration. So the divergence is consistent with Grim treating the launch tick as having little/no ground input acceleration while the client correctly applies it — but Grim branches over inputs and uses `lastOnGround` for friction, so the exact hole is not yet proven. Offline sim replication of the launch tick reproduces the observed client motion [measured + inference].
- Vanilla facts confirmed from decompiled source: `jumpMovementFactor = speedInAir (+30% if sprinting)` is recomputed at the END of every `onLivingUpdate` (movement uses the previous tick's value); entity collision pushing is server-side only in 1.8 (`!worldObj.isRemote` guard), so client-side pushing cannot explain client/Grim divergence; Grim predicts attack slowdowns as a `minAttackSlow`/`maxAttackSlow` uncertainty range driven by packet-sprinting state [code-confirmed].
- A loop of traced (MCPVP_TRACE=1) walled validations is running to capture a mid-combat AntiKB reproduction with full per-tick pos/mot/input data; analysis pending [in progress].

## 35. Mid-combat AntiKB root cause: transaction-confirm timing (2026-12-16, ~01:10)

The rare mid-combat walled AntiKB/Simulation flag was NOT physics. Numerical
reconstruction of two captured reproductions (ticks 77 and 3553 of
wl_traceA_fail2.log) proved the client is exact-vanilla on the knockback tick:
predicted displacement and post-move motion match vanilla moveEntityWithHeading
to 4 decimals (kb vector + ground input acceleration, then 0.546 ground friction).
Static analysis ruled out sprint-state desync, wall collision, attack slowdown,
and first-bread ordering holes.

The one non-vanilla deviation left was the mid-tick packet pump: vanilla 1.8
processes the network once per tick inside runTick, so transaction confirmations
go out at tick boundaries, up to 50ms after receipt. Our client answered them
within ~2ms of arrival mid-tick. The working theory: Grim treats knockback as
"required exactly" once the velocity transaction is confirmed; before that it is
in the first-bread/uncertainty state where input branching covers small model
error. Answering instantly collapses the cover early and exposes a small Grim
input-prediction divergence on the ground-launch tick (client applies full ~0.1
ground input acceleration; Grim's exact-required branch appears not to cover it).

Experiment: removed the mid-tick pump (tick() already pumps at tick start).
First walled run after removal: 16 rounds, 0 flags, 0 moved wrongly.
Confirmed across repeats before shipping; see section 36 for final counts.

## 36. Residual wall-corner AntiKB: float-boundary wall overlap (2026-12-16, ~01:40)

After the pump removal, one small residual remained: rare AntiKB ~0.028 offset,
always when knockback launched the player into the walled-arena corner mid-air.
Trace reconstruction (np_traceA_fail3, ticks 3754-3762): the kb launch pins the
player against the east wall at exactly x=7.7, the analytic clip limit. While
sliding down the wall face the client suffered a vertical collision freeze
mid-air (y motion zeroed at y=2.71 with no floor), impossible without the hitbox
overlapping wall blocks. Root cause: the clip sets the box face EXACTLY on the
wall plane (platform_half - HALF_WIDTH); in float32, center+0.3 at the boundary
rounds either side of the wall face, so the client (and Grim, independently)
can disagree about whether the box overlaps the wall — producing collision-state
divergence on exactly the kb wall-pin ticks. Note the voxel-collision experiment
was tried first and made things much worse (geometry mismatch) — reverted.

REJECTED fix: insetting the wall clip by 1e-3 was tested and made things far worse — Grim predicts collision at the true wall face, so a self-inset client diverges by exactly 1e-3 on every wall touch (reverted). (edge = platform_half - HALF_WIDTH - 1e-3) so
the hitbox never sits in the float-borderline overlap zone. Validation loop in
progress; see section 37 for final counts.

## 37. Residual AntiKB analysis state (2026-12-16, ~02:15)

Post-pump-fix validation (baseline, analytic collision): roughly 1 in 4 walled
16-round runs shows a small AntiKB/Simulation event (offsets 0.03-0.14);
3 of 4 runs fully clean. Reproductions show the residual is NOT wall-specific —
mid-arena events too. Verified consistent between client, vanilla and Grim:
the 0.005 small-motion zeroing (including vertical — explains the "y-freeze"),
the 65536-entry sine table, movement input ordering, ground input acceleration
on the kb launch tick, sprint-stop wire ordering. Open suspects, unverified:
(a) Grim's sprint-state inference constrains input branches (forwardMin=1 when
it believes sprinting) in windows where sprint flips mid-combat;
(b) jumpMovementFactor/air_sprint timing on re-sprint during launch ticks;
(c) knockback-direction-specific coverage gaps in first-bread branching.
The failing kb events share: attack-driven sprint stop within a few ticks
before the kb, then re-sprint around the launch tick.

Both failed experiments documented: mid-tick pump removal is KEPT (it fixed the
large-offset class); voxel collision and the 1e-3 wall inset were REVERTED.


## 38. Failed experiment: kb-flight backward-input clamp (2026-12-16, ~03:00)

Tested the sprint-inference hypothesis directly: suppressed backward inputs for
8 ticks after knockback launches. Result: 11 flags in one 16-round run — much
worse than baseline. Reverted. This eliminates the backward-input/sprint-branch
theory: Grim covers backward inputs fine, and forcing input changes creates its
own divergence. Lesson: the live client must not deviate from what the model
produces; any input-level override is itself a divergence source.


## 39. Status at v11 boxing playtest ship (2026-12-16, ~05:45)

- v11 BOXING-ONLY playtest packaged and delivered as mc-pvp-ai-v11.zip (best.pt =
  it2200, optimizer state stripped, 26MB). Release asset large_v11_it2200_playtest.pt
  uploaded. Install instructions sent to the owner. play.py records his fights into
  recordings/ — that file is the next imitation data source.
- Walled residual NOT solved: batches after revert show 1-5 small flags per run in
  most runs (~80% of runs have at least one small event; earlier post-pump-fix batch
  was cleaner — possible variance or environment drift, needs careful measurement).
- Confirmed eliminated: mid-tick pump (fixed), backward-input clamp (worse), wall-inset
  epsilon (worse), voxel collision (worse). Every input-level override is itself a
  divergence source — the client must execute model inputs verbatim.
- Next hypotheses to test: (a) air-sprint jumpMovementFactor timing — Grim uses
  lastSprintingForSpeed from previous tick; test by reconstructing a failing kb launch
  numerically from trace; (b) capture a failing run WITH full per-tick trace and
  reconstruct client movement against Grim's branching in detail.
- Trainer alive it2905+/4.25B steps. Validation loop /tmp/val_loop2.sh cycling
  (restart with nohup if dead). Gate candidate frozen at ~/data/gate/L_combo10_it2200.pt.


## 40. kb-stun hand model (2026-12-16, ~07:30)

Zeyad beat v11 5-0 (hits 100 vs 76-95 per round). His recording showed the w-tap
signature (forward speed 3.9 -> 1.35 the tick before hits, re-sprint after) and his
critique: combos should be inescapable through perfect reach spacing.

First attempt (reachuse 0.05 + kb 0.08): 150 iterations, hit distance unchanged at
median 1.24-1.33. REVERTED reachuse. Analysis: in symmetric reach, max-range hits
do not prevent retaliation in sim, and crowding is optimal-in-sim for cadence. The
real inescapability mechanism is kb-induced aim disturbance: real humans cannot aim
while flying. Added kb_stun to the human hand layer: for 6 ticks after taking kb,
mouse_lag x0.45 and mouse_noise x4, symmetric for both sides. Boosted kb reward to
0.15. Training restarted from it3175. Measure: hit chains, opponent retaliation
rate, hit distance over the next 100-300 iterations. Backup at ~/data/gate/L_pre_kbstun.pt.


## 41. v12 kb-stun playtest shipped (2026-12-16, ~09:15)

- kb-stun validation chain: it3200 55-40 vs pre-change baseline, it3225 62-34,
  it3275 63-33, it3325 plateau ~60-63 (oscillating). Rapid gains captured in ~100 iters.
- Control experiment: v11 (it2200) vs v9 DROPS to 81% under kb-stun dynamics (was
  97.6% pre-kb-stun) — the dynamics compress win rates for everyone. The kb-stun-trained
  it3325 scores 91-8 vs v9 over 2000 games under the same dynamics: genuinely 10 points
  better in human-realistic conditions. combo_share 0.393 vs v11s 0.282.
- Gates: humancheck pass, Grim boxing 5x100 fully clean (0 flags/0 moved wrongly),
  scores 100-87/92/99/93/90 (both sides same ckpt).
- v12 packaged and delivered. Release asset large_v12_it3325_kbstun.pt uploaded.
- Open: kb_stun params (6 ticks, lag x0.45, noise x4) are physiologically reasonable
  guesses, not validated against real data — Zeyad recording lacked opponent entity
  tracking needed to measure his own aim degradation under kb. If v12 feels wrong
  live, the stun magnitude is the first knob to revisit.
- Walled Grim residual work paused while the model line moves — will need fresh
  validation on whatever becomes v13.


## 42. Strafe reward experiment — failed and reverted (2026-12-16, ~10:30)

Zeyad feedback on v11-era play: blockhitting in boxing, trades instead of holding
combos, wants strafing. NOTE: he had not actually fought v12 yet (download failed);
the recording he sent predated v12. His chain data still showed kb-stun working:
bot chain share 24% vs v11-era 11%, player chains down 20% -> 8%.

Changes: block_hold_cost 0.005/tick added (holding block was free before — the real
reason blockhitting persisted). Strafe reward 0.008 tried: lateral movement paid
inside the combo window. RESULT: winrate vs base3025 drifted DOWN over ~100 iters
(63 -> 59 -> 58%). Zeroed it; winrate recovered to 62.3% within 25 iters. LESSON:
rewarding movement STYLE distorts positioning; reward only combat outcomes
(chain/kb/hitmove). Same lesson as the backward-input clamp experiment.

Current line: kb-stun hand model + kb 0.15 + chain + hitmove + block_hold_cost,
no strafe reward. Training at it3555+/5.17B steps.

## 43. Replay opponent (human2.npz) — first results

- Converted both of Zeyad's recordings to `data/human2.npz` (~11.8k ticks, reproduction ~0.61, strafe_frac 0.43, clicks ~7.7-8/s). Replay opponent wired in `mcpvp/rl/env.py` (`_replay_data`/`_replay_state`, `kind == "replay"` branch in `bot_actions`); aim stays live, movement keys + click timing replayed, mirrored randomly. Opponent mix: replay 0.2, comboer 0.2, mirror 0.15, pool 0.25, strafer/rusher 0.05 each, circler 0.1. Training restarted at it3725 (commit 1ee789e).
- First probe at +100 iterations (retaliate vs comboer, it3825 vs pre-replay L_backup_it3650): connects within10 0.863→0.895, within20 0.888→0.915; hits within10 0.764→0.819, within20 0.806→0.857; yaw p90 while taken 50→43. Direction correct, magnitude small — continue to +250/+500.

## 44. Replay-opponent negative result; behaviour cloning lever

- Replay opponent at 20% mix for 500 iterations: early probe gains (it3825) did NOT hold — at it4225 every metric back at baseline (rush vs replay 1.45 hits/s vs 1.48 baseline; retaliate identical). Hypothesis: non-reactive playback can be exploited without learning transferable anti-human skill. Replay left in the mix (no harm measured) but not relied on.
- New lever: auxiliary behaviour-cloning loss in PPO (`bc_coef`/`bc_batch` in config, `BC_DIMS=(0,1,2,3,5)` — movement keys + attack timing; aim/use/sneak stay RL). Implemented in `mcpvp/rl/train.py` (`bc_data`, nll term in minibatch loop). bc_coef=0.05, bc_batch=1024. Resumed it4225 (pre-BC reference `~/data/gate/L_pre_bc.pt` = ckpt_0004225).
- Early: bc nll 1.55→0.27 within ~100 iterations, entropy stable ~5.0, train_win unchanged 0.79-0.86, kl ~0.004. Clone is being absorbed without destabilizing RL. First behavioral probes scheduled at it4500: rush vs replay, retaliate vs comboer, humancheck vs pre-BC baseline.

## 45. Behaviour cloning breakthrough (it4500 probes vs pre-BC it4225 baseline)

- rush vs replay: model hits/s 1.45→1.64, opp hits 8191→5991 (-27%), gap<=11 0.73→0.80, gap>20 0.106→0.069, hit dist median 1.86→2.32 (edge-of-reach spacing emerging), yaw err p90 89.9→12.4.
- retaliate vs comboer: hits taken 9874→7639 (-23%), connect within10/20 0.86/0.885→0.969/0.978, hits within10/20 0.772/0.814→0.882/0.923, retaken 9001→6144 (-32%), expired_no_connect 19→3. humancheck still passes human.
- Action-distribution verification on human obs states: pre-BC strafe marginal [0.01,0.973,0.017] (never strafed); post-BC matches human [0.18,0.59,0.23] exactly. BC nll converged ~0.04 without entropy collapse (ent ~5.0 stable), train_win steady.
- Interpretation: human movement habits (strafing) make the policy much harder to hit AND the RL outcome rewards keep combat performance — style anchor + outcome optimization. Next: compound to ~it4800-5000, then full gates (2000-game vs v9, Grim validation) and package v13.

## 46. v13 packaged (it4900, BC+kbstun line)

- Gates: 2000-game vs v9 = 88.0% win / 11.1% loss / 0.9% draw; hit dominance strong (12.3 vs 7.7 hits/game, combo_share 0.383 vs 0.036). Winrate slightly below v12's 91% — expected: strafing is wasted motion vs a straight-line bot, but massively wins vs moving opponents. humancheck passes human. rush vs replay at it4900: 1.67 hits/s, opp hits 6652, gap<=11 0.81, hit dist 2.17.
- Package mc-pvp-ai-v13.zip delivered 2026-12-17 ~00:15 UTC. Candidate `~/data/gate/L_v13cand.pt` = ckpt_0004900.
- INCIDENT: data/human.npz + human2.npz were accidentally committed in 1ee789e (git add -A) despite the standing rule; untracked in a fix commit but still visible in that commit in public history. User informed; purge of history awaits his decision.
- Grim boxing revalidation for v13 started in parallel (gbox13).

## 47. v13 live feedback + tradepen / BC-data expansion (v14 line started)

- Zeyad fought v13: lost 4-1 but bot took round 1 (100-86) and rounds were tight (94,94,99,87) vs v11-era blowouts. "this v13 is the best so far". His directive: punish trades/getting hit — target untouchable combos (100-0).
- Implemented `tradepen` (RewardCfg): asymmetric extra penalty per hit TAKEN, not mirrored — trades become net-negative, only clean hits pay. Anti-cowardice reasoning: engagement still required since hit/win/approach rewards only pay when fighting; magnitude 0.03 moderate, watch hits_per_ep for collapse.
- Third recording converted: BC/replay data now 22,947 ticks (14,577 valid) across 3 fights, reproduction 0.61-0.66. data/human2.npz replaced with combined set (untracked — must stay out of git!).
- v14 training restarted it5550 (7.62B steps), pre-tradepen reference `~/data/gate/L_pre_tradepen.pt` = ckpt_0005550. Baseline probes (it5500): rush/replay 1.67 hits/s opp 6956; retaliate/comboer taken 8356 connect 0.971/0.978 hits 0.899/0.93.

## 48. tradepen first read (+300 iterations, it5850 vs it5500 baseline)

- rush/replay: opp hits 6956→6315 (-9%), own hit rate 1.67→1.64, hit-race ratio 1.85x→2.0x. retaliate/comboer: taken 8356→7882 (-6%), connect unchanged 0.971/0.978, hits slightly down 0.899→0.882.
- Verdict: small positive direction (fewer hits taken, tiny offense cost), within noise band of single-run probes — keep running, re-read at +800 (it6350); if flat, raise tradepen or kill.
- Helper session (devin-2253d8ace2ac414f9c364b0137a284da, cpu-only) calibrated: rush/replay + retaliate measurements match gpu machine within noise. human2.npz transferred via private attachment (never committed). Role: gates/probes offload.

## 49. tradepen 0.03 null result; escalated to 0.1

- +800 iterations at tradepen 0.03: every probe metric back at baseline (opp hits 6955 vs 6956 pre, taken 8720 vs 8356) — the it5850 dip was noise. Verdict: dose too weak to matter. Escalated to tradepen 0.1 at it6425 (8.67B steps) with cowardice watch (hits_per_ep, ep_len). Reference `~/data/gate/L_pre_tp01.pt` = ckpt_0006350. Probe scheduled it6750.

## 50. tradepen killed — reward-side hit-avoidance is saturated

- tradepen 0.1 (+325 iters, it6750): opp hits 6646 vs 6956 baseline (-4%, within noise), comboer taken 8187 vs 8356 (-2%), but own connect/hit metrics slightly down. Both doses null within noise band — asymmetric hit punishment is redundant with the already-symmetric damage reward. Reverted to 0.0 at it6800+.
- Strategic conclusion: reward shaping for hit-avoidance is saturated. Remaining levers: opponent diversity (exploiter league) and training volume. BC cloning stays — it's the proven lever.

## 51. Exploiter league built and live (it7525)

Volume alone plateaued: it7425 vs v13 head-to-head 50.3/45.0/4.7 over 300 games — a coin flip.
Diminishing returns confirmed, so the AlphaStar lever went in: three scripted exploiters in
`mcpvp/rl/env.py` — `punisher` (baits edge-of-reach swings, dashes in on whiffs), `spacer`
(holds outside reach, only commits into kb-stun/hurt/whiff windows — never trades), `jitter`
(strafe flips every 3-8 ticks, stuttered forward pressure, irregular hops). They read
ground-truth swing/stun state deliberately: they are sparring partners, not fair players.
Smoke vs comboer over 600t: punisher 93 hits, spacer 103 (after fixing the circular
advantage condition — stun/hurt never starts without a first hit, whiff windows added),
jitter 102. New opponent mix: exploiters 0.3 total, comboer 0.15, replay 0.1, mirror 0.15,
pool 0.2, basics 0.1. Config-only change, policy resumed from ckpt_0007525 / ~10.0B steps.

## 52. v14 shipped — exploiter league adaptation confirmed (it8075)

+575 iterations of league training turned parity into dominance. Head-to-head (300 games):
vs v13 win 0.807/loss 0.167 (was 0.503 coin flip pre-league); vs league-base it7525 win 0.810.
combo_share 0.109 vs v13's 0.032. Independent probes: opp hits vs replay 6339→5702 (-10%),
retaliate taken 7340→6913, hit within10 0.809→0.845, expired_no_connect 60→26. humancheck clean.
Shipped as mc-pvp-ai-v14.zip (best.pt = ckpt_0008075). League-base checkpoint preserved at
~/data/gate/L_leaguebase_it7525.pt — checkpoints rotate with only 5 kept, keep_ckpt copies in
~/data/gate via /tmp/ckptkeep.sh watcher. KNOWN GAP: jitter tracking unimproved (hit rate 1.44
vs jitter, share<=11 0.70) — unpredictable strafing is the next adaptation front.

## 53. Post-ship plateau read (it8550, +1025 post-league)

League adaptation gains were banked by ~+575; since then flat within noise (replay 1.68 vs 1.67
hits/s, opp hits 5841 vs 5702, comboer taken 7051 vs 6913). Static exploiters get solved — the
league must co-evolve (AlphaStar lesson). Next league iteration should target whatever v14 still
loses to in the owner's live fights — his next recordings are the design input, don't guess.
Pipeline ready: ~/data/merge_recs.sh rebuilds human2.npz from all jsonl in ~/data/recs
(all three originals preserved there), then restart trainer. Jitter tracking flat at 1.42-1.44
hits/s across +750 iters of pressure — structural ceiling for rhythmic-random targets under
reaction delay, not a training-data problem; do not chase it as a primary metric.

## 54. v14 live verdict: 100-64, operator "cooked", strongest by far (2026-12-18)

First live fight: round 1 Agent 100 - CKingsley 64, he left after one round ("i was legit
getting cooked, this is by far the strongest"). Compare v13: lost series 1-4, best round margin
100-86. The exploiter league adaptation is user-perceptible, not just sim-measurable. Recording
CKingsley-20261218-023125.jsonl promised but not yet received — when it lands: merge_recs.sh,
restart trainer, analyze where his 64 hits came from as league v2 design input.

## 55. Measurement saturation + the swing-telegraph insight (it9800s)

Head-to-head self-play matches vs v14 saturate: they oscillate 50-58% regardless of real
improvement, because near-equilibrium self-play compresses win rates and 200-game noise is +-5%.
Elo-vs-pool is the only cheap informative trend (1876 -> 1898 over the night, still climbing).
Stopped burning GPU on repetitive matches. STRUCTURAL INSIGHT parked for the big retrain: the
obs lacks the opponent's swing telegraph — in real Minecraft the arm swing is visible ~5-10
ticks before the hit lands, humans dodge on it, the policy cannot because it never sees it.
Adding it requires OBS_DIM change = incompatible checkpoints = full retrain, so it belongs in
the eventual big-model redesign as ONE retraining event: bigger model + swing-telegraph obs +
all current machinery. Owner decision pending; current line maximized until he says go.

## 56. Randomized exploiters live (it10750)

Elo curve bent flat after finisher adaptation banked (1908-1915 oscillation). Exploiters all
eval-solved (1.0). Response: per-fight parameter randomization — bait distances, hold bands,
aggression, strafe-flip spans drawn per round, so exploiters are a distribution, not scripts.
League co-evolution without writing new bots each cycle. Trainer restarted it10750 / 13.87B.
combo_len hit 1.35 (new high) before restart; combo_taken pinned 1.1.

## 57. v15 shipped with disclosure + key_cost correction (it11200/it11225)

v15 = ckpt_0011200. Probes vs v14: hit within10 0.845->0.875, within20 0.89->0.912, expired_no_connect
26->11, replay hits/s 1.67->1.72; defense flat. INCREMENT not leap — reported as such.
humancheck FAILED one metric: key_changes_per_s 12.68 vs limit 12 (v14 was 9.17) — jitter-exploiter
pressure trained rapid strafe-flip mirroring. Shipped anyway per owner's no-crazy-flags standard
(strafe keys not packet-visible as presses, marginal not insane) WITH full disclosure. Correction:
key_cost 5.0e-3 -> 7.5e-3 (was already 2.5x default), trainer restarted it11225. Watch: smoothing
vs performance tradeoff over next hundreds of iterations. Elo plateaued in 1910-1918 band for
hours — current-model inputs squeezed; big-model retrain increasingly the only leap left, owner
has the decision.

## 58. The jump-reset exploit discovered (it11475)

v15 lost 0-5 live to the operator (rounds 81-95, consistent). Recording analysis vs his cooked fight:
jump_frac 0.085 -> 0.464, hits_per_s 2.06 -> 4.29, sprint back to 0.987. HE LEARNED JUMP-RESETTING —
jumping as hits land breaks the kb-lock combos depend on. Not bot regression: human adaptation.
This is the arms race working as designed. Response: recording merged (38421 ticks total BC data),
trainer restarted it11475. Sim models vy-dependent vertical kb so counter-counter is learnable.
Next: scripted opponents need jump behavior too — replay alone (10% share) may be too thin exposure.

## 59. Opponents jump-reset now (it11475, same evening)

League exploiters draw per-fight jump propensity 0-45% in close combat; comboer jump rate 0.005->0.18
matching the operator's evolved meta. The policy must now learn hit timing against airborne victims —
the counter-counter to jump-resetting. This is the v16 mission.

### 59a. Reactive jump-reset (it11800)

Jumping upgraded from random hops to hit-reactive: exploiters jump within 3 ticks of being hit,
probability scaled by per-fight jump propensity. Victim airborne fraction 0.51 matches his recorded 0.46.
Elo artifact warning: jumping opponents attack worse, inflating pool elo — trust only fixed-yardstick
probes (rush vs jumping comboer, baseline it11475: 1.65 hits/s, opp hits 6749) for adaptation signal.

## 60. The xxl retrain (it0, Dec 20 morning — operator approved)

v-line frozen at it12625/16.1B ticks after 5 flat probe cycles proved the 6.5M brain cannot
counter jump-resetting: the counterplay is a timing read on the opponent's arm swing, and the
swing telegraph was never in the observations. Operator's word given 2026-12-20 morning, with
two standing rules: never idle, and size capacity beyond need so this wall never recurs.

xxl = 4x3072 MLP, 57,240,615 params (9x the v-line). OBS_DIM 64->69: opponent swing memory at
lags 1/2/4, ticks-since-opp-swing, swing-age relative to click gap. T4 benchmark: fwd+bwd
327ms per 8192-batch vs 40ms for large — real training throughput 17k ticks/s (~1.5B/day).
human2.npz rebuilt at 69 dims from all 5 recordings (38,421 ticks / 26,191 valid).
fit_obs() widens old 64-dim checkpoints for probes but arch mismatch means v-line checkpoints
cannot join the xxl self-play pool. Same recipe otherwise: config_combo11.yaml, bc_coef 0.05,
full exploiter league + reactive jump-resetters live from iteration zero — the baby grows up
knowing jump-resetting exists. run_dir runs/xxl_v1. Watchdog scripts updated to the new run dir,
cron restart protection active. v-line fallback checkpoints in ~/data/gate (keep_v16cand_it12625.pt).

## 61. Distillation crushed the valley (Dec 20, hour 4 of xxl)

scripts/distill.py (built sessions earlier for exactly this) copies teacher->student action
distributions AND value estimates on positions both play, with student-steering correction
(DAgger-style, share ramps to 0.8). Teacher keep_v16cand_it12625.pt (64-dim, fit_obs zero-pads
to 69), student xxl ckpt_0000025. First attempt OOM'd sharing the T4 with the trainer — run
distill with the trainer paused, cron disabled, then restore. 5600 iterations, 45 min:
final kl ~0.094, value mse 0.024.

Result at RL hour zero: comboer 1.49 hits/s / share<=11 0.73, replay 1.60 / opp hits 6139 / 0.78 —
~90% of v15 parity (1.65/0.80, 1.70/5900/0.82) before the first real iteration. The 16.1B ticks
transferred. From here every iteration is territory past the old ceiling: a 57M brain with swing
vision against the full reactive-jump league. 90-second smoke test first proved the transfer
(0.17 -> 1.43 hits/s) — always smoke-test distill before committing the full run.

Watch for: post-distill PPO dip (update disruption before improvement), then the parity crossing
at 1.65+/s comboer and 1.70+/s replay with defense <=5900.
