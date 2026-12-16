import numpy as np

from mcpvp.rl.env import ACTION_DIMS, BOTS, OBS_DIM, PITCH_BINS, YAW_BINS, DuelEnv, HumanCfg, bot_actions
from mcpvp.sim.duel import HIST, DuelSim, Rules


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
    free = HumanCfg(jerk_cost=0.0, key_cost=0.0, sneak_cost=0.0, block_cost=0.0, gaze_cost=0.0)
    env = DuelEnv(64, Rules(walls=True), RewardCfg(approach=0.0, aim=0.0), human=free)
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


def _act(n, **kw):
    a = np.zeros((n, 2, len(ACTION_DIMS)), np.int64)
    a[..., 0] = a[..., 1] = 1
    a[..., 7], a[..., 8] = len(YAW_BINS) // 2, len(PITCH_BINS) // 2
    for k, v in kw.items():
        a[..., int(k[1:])] = v
    return a


def test_metadata_sprint_flag_does_not_apply_speed_modifier():
    # Entity data writes only the shared sprint flag. EntityLivingBase.setSprinting is
    # what adds/removes the speed modifier, and metadata never calls it.
    def step_with_attr(attr):
        sim = DuelSim(1, Rules(walls=True))
        sim.reset(np.array([True]))
        sim.sprint[0, 0] = True
        sim.sprint_attr[0, 0] = attr
        z = lambda v: np.full((1, 2), v, np.float32)
        b = lambda v: np.full((1, 2), v, bool)
        sim.step(z(1), z(0), b(False), b(True), b(False), b(False), b(False),
                 np.zeros((1, 2), np.float32), np.zeros((1, 2), np.float32))
        return sim.pos[0, 0].copy(), bool(sim.sprint_attr[0, 0])

    without, kept_off = step_with_attr(False)
    with_attr, _ = step_with_attr(True)
    assert kept_off is False
    assert abs(float(without[2] - with_attr[2])) > 0.02


def test_mouse_turn_rate_ramps_instead_of_jumping():
    env = DuelEnv(4, Rules(walls=True), human=HumanCfg(mouse_noise=0.0))
    flick = _act(4, a7=len(YAW_BINS) - 1)
    rates = []
    for _ in range(6):
        y0 = env.sim.yaw.copy()
        env.step(flick)
        rates.append(float(wrap_deg(env.sim.yaw - y0)[0, 0]))
    top = float(YAW_BINS[-1])
    assert rates[0] == top * 0.5 and all(b > a for a, b in zip(rates, rates[1:])) and rates[-1] < top


def wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


def test_click_rate_is_capped_at_human_speed():
    env = DuelEnv(256, Rules(walls=True))
    clicks = 0
    for _ in range(200):
        clicks += int(env.motor(_act(256, a5=1))[5].sum())   # button held down on every tick
    cps = clicks / (200 * 256 * 2) * 20.0
    assert cps <= 20.0 / (1 + env.hm.click_gap[0]) and cps >= 20.0 / (1 + env.hm.click_gap[1]) - 0.5


def test_weighted_click_gaps_support_irregular_spam_clicking():
    hm = HumanCfg(click_gap_weights=(0.82, 0.14, 0.03, 0.01), click_persist=0.0)
    env = DuelEnv(512, Rules(walls=True), human=hm)
    clicks = 0
    for _ in range(400):
        clicks += int(env.motor(_act(512, a5=1))[5].sum())
    cps = clicks / (400 * 512 * 2) * 20.0
    assert 15.5 < cps < 18.0
    assert env.click_wait.max() <= 3


def test_hit_sprint_gap_exposes_stop_packet_in_attribute_desync():
    import types
    sim = DuelSim(1, Rules(open=True, damage_enabled=False))
    sim.reset(np.array([True]))
    sim.sprint[0, 0] = True
    sim.sprint_attr[0, 0] = False
    sim.sent_sprint[0, 0] = True
    hit = np.zeros((1, 2), bool)
    hit[0, 0] = True

    def raycast(self, sneak):
        return hit.copy(), np.zeros((1, 2), bool)

    sim._raycast = types.MethodType(raycast, sim)
    z = lambda v: np.full((1, 2), v, np.float32)
    b = lambda v: np.full((1, 2), v, bool)
    gap = sim.sprint & ~sim.sprint_attr
    tick = int(sim.t[0] % HIST)
    sim.step(z(1), z(0), b(False), b(True), b(False), b(True), b(False),
             np.zeros((1, 2), np.float32), np.zeros((1, 2), np.float32),
             hit_sprint_gap=gap)
    assert not sim.sprint[0, 0] and not sim.sprint_attr[0, 0]
    assert sim.q_sprint[0, 0, tick] == -1


def test_sneak_spam_and_jerky_aim_cost_reward():
    from mcpvp.rl.env import RewardCfg
    quiet = RewardCfg(approach=0.0, aim=0.0)
    env = DuelEnv(4, Rules(walls=True), quiet, start_dist=(12.0, 12.0), human=HumanCfg(key_jitter=0.0))
    assert np.abs(env.step(_act(4))[0]).max() == 0.0
    r = env.step(_act(4, a4=1))[0]
    assert np.allclose(r, -env.hm.sneak_cost)
    r = env.step(_act(4, a4=1, a7=len(YAW_BINS) - 1))[0]
    assert np.allclose(r, -env.hm.jerk_cost * float(YAW_BINS[-1]) * env.hm.mouse_lag)


def test_reaction_delay_hides_recent_opponent_motion():
    slow, fast = (DuelEnv(1, Rules(walls=True), max_latency=0, start_dist=(6.0, 6.0), yaw_noise=0.0,
                          human=HumanCfg(reaction=k)) for k in (3, 0))
    seen = {}
    for name, env in (("slow", slow), ("fast", fast)):
        first = env.obs()[0, 0, :4].copy()
        a = _act(1)
        a[0, 1, 0] = 2          # opponent walks forward
        ticks = 0
        while np.array_equal(env.obs()[0, 0, :4], first):
            env.step(a)
            ticks += 1
        seen[name] = ticks
    assert seen["slow"] - seen["fast"] == 3


def test_key_changes_sometimes_land_a_tick_late():
    env = DuelEnv(2000, Rules(walls=True))
    late = ~env.motor(_act(2000, a2=1))[2]          # jump pressed on this tick by everyone
    assert abs(late.mean() - env.hm.key_jitter) < 0.05
    assert env.motor(_act(2000, a2=1))[2].mean() > 0.9


def test_edge_is_only_ever_the_opponents():
    """Sparring edges go to side 1; the learner keeps normal reach and its hand limits."""
    from mcpvp.rl.env import EDGE_RAW, EdgeCfg
    env = DuelEnv(64, Rules(), seed=3, edge=EdgeCfg(reach=(1.0, 1.0)))
    env.edge_on[:] = EDGE_RAW
    env._reset(np.ones(64, bool))
    assert (env.sim.reach[:, 0] == Rules().reach).all() and (env.sim.reach[:, 1] == Rules().reach + 1.0).all()
    assert not env.raw[:, 0].any() and env.raw[:, 1].all()
    env.edge_on[:] = 0
    env._reset(np.ones(64, bool))
    assert (env.sim.reach == Rules().reach).all() and not env.raw.any()


def test_old_checkpoint_widens_without_changing_its_output():
    import torch
    from mcpvp.rl.env import OBS_DIM
    from mcpvp.rl.model import Policy, fit_obs
    old = Policy("small", obs_dim=OBS_DIM - 3)
    state, widened = fit_obs(old.state_dict())
    new = Policy("small")
    new.load_state_dict(state)
    x = torch.randn(8, OBS_DIM)
    assert widened and torch.allclose(old.actor(x[:, :-3]), new.actor(x), atol=1e-6)


def test_open_ground_has_no_edge_and_reads_as_arena_centre():
    """Boxing floor: a player far from the origin stays supported and sees no walls nearby."""
    from mcpvp.rl.env import ACTION_DIMS, DuelEnv
    from mcpvp.sim.duel import Rules
    env = DuelEnv(4, Rules(open=True, damage_enabled=False, hits_to_win=3), seed=5)
    env.sim.pos[:, :, 0] += 500.0
    env._geom()
    act = np.zeros((4, 2, len(ACTION_DIMS)), np.int64)
    act[..., 0], act[..., 1], act[..., 3] = 2, 1, 1
    act[..., 7], act[..., 8] = 4, 4
    for _ in range(40):
        env.step(act)
    assert (env.sim.pos[..., 1] >= 0).all() and (np.abs(env.sim.pos[..., 0]) > 400).all()
    o = env.obs()
    assert np.allclose(o[..., 32:34], 0.0) and (o[..., 39] == 1.0).all()


def test_boxing_round_ends_at_hit_target_without_damage():
    from mcpvp.rl.env import ACTION_DIMS, DuelEnv, bot_actions
    from mcpvp.sim.duel import Rules
    env = DuelEnv(64, Rules(open=True, damage_enabled=False, hits_to_win=3, max_ticks=2400), seed=6)
    rng, seen = np.random.default_rng(0), np.zeros(64, bool)
    for _ in range(1500):
        act = np.zeros((64, 2, len(ACTION_DIMS)), np.int64)
        act[:, 0], act[:, 1] = bot_actions("chaser", env, 0, rng), bot_actions("idle", env, 1, rng)
        health = env.sim.health.copy()
        _, done, info = env.step(act)
        assert (health == 20.0).all()
        fresh = done & ~seen
        assert (info["hits"][fresh, 0] == 3).all() and (info["winner"][fresh] == 0).all()
        seen |= done
    assert seen.mean() > 0.9


def test_swing_reward_pays_only_client_side_entity_connections():
    import types
    from mcpvp.rl.env import RewardCfg
    free = HumanCfg(mouse_lag=1.0, mouse_noise=0.0, click_gap=(0, 0), click_persist=0.0,
                    key_jitter=0.0, reaction=0, jerk_cost=0.0, key_cost=0.0,
                    sneak_cost=0.0, block_cost=0.0, gaze_cost=0.0)
    rw = RewardCfg(win=0.0, damage=0.0, approach=0.0, aim=0.0, hit=0.0, combo=0.0, swing=0.1)
    env = DuelEnv(1, Rules(open=True, damage_enabled=False, max_ticks=100), rw,
                  start_dist=(8.0, 8.0), yaw_noise=0.0, max_latency=0, human=free)
    hit = np.zeros((1, 2), bool)

    def raycast(self, sneak):
        return hit.copy(), np.zeros((1, 2), bool)

    env.sim._raycast = types.MethodType(raycast, env.sim)
    act = _act(1, a5=1)
    hit[:, 0] = False
    miss_rew = env.step(act)[0][0, 0]
    hit[:, 0] = True
    hit_rew = env.step(act)[0][0, 0]
    assert miss_rew == 0.0 and hit_rew == 0.1


def test_air_reward_charges_only_raycast_misses():
    import types
    from mcpvp.rl.env import RewardCfg
    free = HumanCfg(mouse_lag=1.0, mouse_noise=0.0, click_gap=(0, 0), click_persist=0.0,
                    key_jitter=0.0, reaction=0, jerk_cost=0.0, key_cost=0.0,
                    sneak_cost=0.0, block_cost=0.0, gaze_cost=0.0)
    rw = RewardCfg(win=0.0, damage=0.0, approach=0.0, aim=0.0, hit=0.0, combo=0.0,
                   swing=0.0, air=-0.2)
    env = DuelEnv(1, Rules(open=True, damage_enabled=False, max_ticks=100), rw,
                  start_dist=(8.0, 8.0), yaw_noise=0.0, max_latency=0, human=free)
    hit = np.zeros((1, 2), bool)

    def raycast(self, sneak):
        return hit.copy(), np.zeros((1, 2), bool)

    env.sim._raycast = types.MethodType(raycast, env.sim)
    act = _act(1, a5=1)
    hit[:, 0] = False
    miss_rew = env.step(act)[0][0, 0]
    hit[:, 0] = True
    hit_rew = env.step(act)[0][0, 0]
    assert miss_rew == -0.2 and hit_rew == 0.0


def test_comboer_uses_persistent_wtaps_and_strafes():
    assert "comboer" in BOTS
    env = DuelEnv(16, Rules(open=True, damage_enabled=False, hits_to_win=99), seed=11)
    rng = np.random.default_rng(0)
    seen_forward_neutral = False
    seen_strafe = np.zeros(3, bool)
    durations = []
    last = None
    run = 0
    for _ in range(160):
        a = bot_actions("comboer", env, 1, rng)
        assert a.shape == (16, 9) and (a[:, 0] >= 0).all() and (a[:, 0] <= 2).all()
        seen_forward_neutral |= bool((a[:, 0] == 1).any())
        for v in (0, 1, 2):
            seen_strafe[v] |= bool((a[:, 1] == v).any())
        cur = tuple(np.bincount(a[:, 1], minlength=3).argsort()[-2:][::-1])
        run = run + 1 if cur == last else 1
        durations.append(run)
        last = cur
        env.step(np.stack([bot_actions("idle", env, 0, rng), a], 1))
    assert seen_forward_neutral and seen_strafe[0] and seen_strafe[2] and max(durations) >= 3


def test_hitmove_shape_matches_measured_forward_recovery():
    from mcpvp.rl.env import HITMOVE_TARGET, hitmove_shape
    assert hitmove_shape(np.array(0), np.array(HITMOVE_TARGET[0])) == 1.0
    assert hitmove_shape(np.array(0), np.array(HITMOVE_TARGET[0] + 5.0)) == 0.0
    assert hitmove_shape(np.array(13), np.array(3.0)) == 0.0
    assert 0.0 < hitmove_shape(np.array(4), np.array(0.0)) < 1.0


def test_chain_rewards_fast_hits_more_than_slow_hits():
    from mcpvp.rl.env import chain_shape
    assert chain_shape(np.array(10.0)) == 1.0
    assert chain_shape(np.array(15.0)) == 0.5
    assert chain_shape(np.array(20.0)) == 0.0
