# Rocket League training methodology

## Provenance

No record of the earlier Rocket League project (code, configs, logs, checkpoints, results)
was found in the session history or memory available to this project. Nothing below is
reconstructed from that project. The only sources are the two RLGym documentation pages the
operator supplied:

- https://rlgym.org/Getting%20Started/quickstart/
- https://rlgym.org/Rocket%20League/training_an_agent/

Whether the earlier project deviated from these pages (rewards, network sizes, hours trained,
final skill) is unknown.

## What the pages describe

| Area | RLGym tutorial |
|---|---|
| Simulator | RocketSim, a standalone reimplementation of the game physics that runs far faster than the game |
| Parallelism | One environment per process, `n_proc=32`; inference batched once ~90% of processes are waiting (`min_inference_size`) |
| Algorithm | PPO (`rlgym-ppo`), separate policy and critic MLPs |
| Networks | Quickstart `[512, 512]`; tutorial `[2048, 2048, 1024, 1024]` |
| Batch | 100k timesteps per iteration, experience buffer 300k (2-3x batch), minibatch 50k, 2 epochs |
| Optimizer | Policy and critic learning rate 1e-4, entropy coefficient 0.01 |
| Normalization | Returns standardized, observations hand-scaled to roughly [-1, 1] instead of running statistics |
| Actions | Discrete lookup table of control combinations, each held for 8 physics ticks |
| Episodes | Terminate on goal; truncate after 30 s without a ball touch or 300 s total |
| Resets | State mutators (kickoff positions, team sizes) |
| Rewards | Weighted sum: sparse goal (10) plus small dense shaping (speed toward ball 0.01, ball velocity toward goal 0.1, in-air 0.002) |
| Opponent | The other team is driven by the same policy (self-play against the current self) |
| Metrics | Mean episode reward, policy entropy, collected steps/s, consumed steps/s; optional wandb |
| Checkpoints | Every 1M timesteps, 1B-step budget |

## What transfers to Minecraft PvP, and how it is used here

| Concept | Minecraft implementation |
|---|---|
| Fast standalone simulator validated against the game | `mcpvp/sim/duel.py`, checked tick-for-tick against the real 1.8.9 classes (`tests/test_golden.py`) |
| CPU collects, GPU learns | NumPy vectorized duels on CPU, policy inference and PPO on the T4 in FP16 |
| Large PPO batches, few epochs | Same shape of schedule, sized for 16 GB VRAM |
| Discrete action table | Multi-discrete keys plus binned mouse deltas |
| Hand-scaled observations | Fixed coefficients for position, velocity, angles |
| Sparse objective plus small dense shaping | Win/loss dominates; damage and hit shaping kept small |
| No-progress truncation | Tick limit per duel |
| Steps/s and entropy as health metrics | Logged every iteration |

Not transferred: car, ball and boost physics, Rocket League rewards and observations, and any
weights. The Minecraft policy starts from random initialization.

Added beyond the tutorial, because pure current-self play is known to cycle: a pool of
historical checkpoints as opponents, Elo tracking, scripted reference opponents for
evaluation, and a curriculum with measured promotion criteria.
