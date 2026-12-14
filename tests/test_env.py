import numpy as np

from mcpvp.rl.env import ACTION_DIMS, BOTS, OBS_DIM, DuelEnv, bot_actions
from mcpvp.sim.duel import Rules


def _run(env, kinds, ticks, seed=0):
    rng = np.random.default_rng(seed)
    wins = np.zeros(3)
    for _ in range(ticks):
        act = np.stack([bot_actions(k, env, i, rng) for i, k in enumerate(kinds)], 1)
        rew, done, info = env.step(act)
        assert np.isfinite(rew).all()
        for w in (0, 1, -1):
            wins[w] += (info["winner"][done] == w).sum()
    return wins


def test_obs_shape_and_range():
    env = DuelEnv(64, Rules(walls=True))
    rng = np.random.default_rng(0)
    for _ in range(300):
        o = env.obs()
        assert o.shape == (64, 2, OBS_DIM) and np.isfinite(o).all() and np.abs(o).max() < 20
        env.step(np.stack([rng.integers(0, d, (64, 2)) for d in ACTION_DIMS], -1))


def test_rewards_are_zero_sum_without_shaping():
    from mcpvp.rl.env import RewardCfg
    env = DuelEnv(64, Rules(walls=True), RewardCfg(approach=0.0, aim=0.0))
    rng = np.random.default_rng(0)
    for _ in range(300):
        act = np.stack([bot_actions("chaser", env, i, rng) for i in (0, 1)], 1)
        rew, _, _ = env.step(act)
        assert np.abs(rew.sum(1)).max() < 1e-6


def test_chaser_beats_idle():
    assert "chaser" in BOTS
    wins = _run(DuelEnv(128, Rules(walls=True)), ("chaser", "idle"), 600)
    assert wins[0] > 100 and wins[1] == 0


def test_observation_hides_undelayed_opponent():
    env = DuelEnv(8, Rules(walls=True), max_latency=2)
    before = env.obs().copy()
    env.sim.pos[:, 1, 0] += 3.0   # teleport the opponent without any packet history
    env._geom()
    assert np.array_equal(before[:, 0], env.obs()[:, 0])
