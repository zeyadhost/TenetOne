"""Simulator vs traces recorded from the real Minecraft 1.8.9 server classes.

tests/golden/traces.jsonl is produced by scripts/golden.sh (harness/java/Golden.java).
"""
import json
import pathlib

import numpy as np
import pytest

from mcpvp.sim.duel import HIST, DuelSim, Rules
from mcpvp.sim.world import box_at

G = pathlib.Path(__file__).parent / "golden"
# Positions are doubles driven by float32 trig; the port keeps the same widths, so only
# rounding in the last bits may differ.
POS_TOL = 1e-9


def _load():
    traces = {}
    for line in (G / "traces.jsonl").read_text().splitlines():
        d = json.loads(line)
        traces[d["name"]] = d
    scen, cur = {}, None
    for line in (G / "scenarios.txt").read_text().splitlines():
        p = line.split()
        if p[0] in ("MOVE", "ATK", "BMOVE", "PLACE"):
            left = int(p[3]) if p[0] == "BMOVE" else int(p[2]) if p[0] == "PLACE" else 0
            cur = scen[p[1]] = dict(kind=p[0], head=p[2:], ticks=[], blocks=[], left=left)
        elif cur["left"]:
            cur["blocks"].append([int(x) for x in p])
            cur["left"] -= 1
        else:
            cur["ticks"].append([float(x) for x in p])
    return traces, scen


TRACES, SCEN = _load()
MOVES = [k for k, v in SCEN.items() if v["kind"] == "MOVE"]
PLACES = [k for k, v in SCEN.items() if v["kind"] == "PLACE"]
BMOVES = [k for k, v in SCEN.items() if v["kind"] == "BMOVE"]
ATKS = [k for k, v in SCEN.items() if v["kind"] == "ATK"]


def _bool(x):
    return np.array([[bool(x), False]])


def _num(x):
    return np.array([[x, 0.0]])


# The harness builds block scenarios 30 blocks above the superflat floor; stop before reaching it.
FALL_LIMIT = -25.0
PARK = (10, 0, 10)   # the unused second player stands on its own block


@pytest.mark.parametrize("name", BMOVES)
def test_block_collision_matches_real_game(name):
    sc = SCEN[name]
    sim = DuelSim(1, Rules(voxel=True, void_y=-1e9, max_ticks=10**6))
    sim.reset(np.ones(1, bool), dist=4.0, lat=0)
    sim.world.occ[:] = False
    sim.world.set(0, np.array(sc["blocks"] + [[PARK[0], -1, PARK[2]]]))
    sim.pos[0, 0] = [float(x) for x in sc["head"][2:5]]
    sim.pos[0, 1] = (PARK[0] + 0.5, 0.0, PARK[2] + 0.5)
    sim.yaw[:] = 0.0
    want = np.array(TRACES[name]["trace"])
    for i, (fw, st, jump, key, yaw, sneak) in enumerate(sc["ticks"]):
        sim.yaw[0, 0] = np.float32(yaw)
        if want[i][1] < FALL_LIMIT:
            break
        sim.step(_num(fw), _num(st), _bool(jump), _bool(key), _bool(sneak), _bool(0), _bool(0), _num(0), _num(0))
        got = np.concatenate([sim.pos[0, 0], sim.mot[0, 0], [sim.on_ground[0, 0]]])
        assert np.abs(got - want[i]).max() < POS_TOL, f"tick {i}: {got} != {want[i]}"


def test_block_placement_matches_real_game():
    """One right click with a block in hand: targeted block, face and placement result."""
    n = len(PLACES)
    sim = DuelSim(n, Rules(voxel=True, void_y=-1e9, blocks=64))
    sim.reset(np.ones(n, bool), dist=4.0, lat=0)
    sim.world.occ[:] = False
    sneak = np.zeros((n, 2), bool)
    for i, name in enumerate(PLACES):
        sc = SCEN[name]
        x, y, z, yaw, pitch, sn = [float(v) for v in sc["head"][1:7]]
        sim.world.set(i, np.array(sc["blocks"] + [[PARK[0], -1, PARK[2]]]))
        sim.pos[i, 0] = (x, y, z)
        sim.pos[i, 1] = (PARK[0] + 0.5, 0.0, PARK[2] + 0.5)
        sim.yaw[i, 0], sim.pitch[i, 0] = yaw, pitch
        sneak[i, 0] = bool(sn)
    # The opponent is drawn from its packet history; keep it parked there too so it cannot be aimed at.
    sim.h_pos[:] = sim.pos[:, :, None, :]
    sim.bb_lo, sim.bb_hi = box_at(sim.pos)
    before = sim.world.occ.copy()
    zero, off = np.zeros((n, 2)), np.zeros((n, 2), bool)
    use = off.copy()
    use[:, 0] = True
    sim.step(zero, zero, off, off, sneak, off, use, zero, zero, slot=np.ones((n, 2), np.int8))
    for i, name in enumerate(PLACES):
        want = TRACES[name]
        assert bool(sim.aim_block[i, 0]) == want["hit"], name
        if want["hit"]:
            assert (list(sim.aim_cell[i, 0]), int(sim.aim_side[i, 0])) == (want["cell"], want["side"]), name
        new = np.argwhere(sim.world.occ[i] & ~before[i]) + sim.world.org
        assert new.tolist() == ([want["placed"]] if want["placed"] else []), name
        assert bool(sim.ev["place"][i, 0]) == bool(want["placed"]), name
        assert sim.blocks_left[i, 0] == 64 - bool(want["placed"]), name
    assert sum(bool(TRACES[k]["placed"]) for k in PLACES) > n // 4, "too few successful placements to be a test"
    assert sum(TRACES[k]["hit"] and not TRACES[k]["placed"] for k in PLACES) > 10, "too few refused placements"


@pytest.mark.parametrize("voxel", [False, True])
@pytest.mark.parametrize("name", MOVES)
def test_movement_matches_real_game(name, voxel):
    sim = DuelSim(1, Rules(platform_half=1000.0)) if not voxel else DuelSim(1, Rules(platform_half=18.0, voxel=True))
    sim.reset(np.ones(1, bool), dist=4.0 if voxel else 200.0, lat=0)
    sim.pos[0, 0] = 0.0
    sim.yaw[:] = 0.0
    want = np.array(TRACES[name]["trace"])
    for i, (fw, st, jump, key, yaw) in enumerate(SCEN[name]["ticks"]):
        sim.yaw[0, 0] = np.float32(yaw)
        sim.step(_num(fw), _num(st), _bool(jump), _bool(key), _bool(0), _bool(0), _bool(0), _num(0), _num(0))
        got = np.concatenate([sim.pos[0, 0], sim.mot[0, 0], [sim.on_ground[0, 0]]])
        assert np.abs(got - want[i]).max() < POS_TOL, f"tick {i}: {got} != {want[i]}"


def _place(sim, dx, dz, yaw, crit):
    sim.pos[0, 0] = (dx, 0.5 if crit else 0.0, dz)
    sim.pos[0, 1] = 0.0
    sim.mot[:] = (0.0, -0.0784000015258789, 0.0)
    sim.yaw[0, 0] = yaw
    # A crit attacker stands half a block higher, so it has to look down at the body.
    sim.pitch[0, 0] = 25.0 if crit else 0.0
    sim.on_ground[0] = (not crit, True)
    sim.fall[0] = (0.3 if crit else 0.0, 0.0)
    sim.click_delay[:] = 0
    sim.h_pos[:] = sim.pos[:, :, None, :]
    sim.h_yaw[:] = sim.yaw[:, :, None]
    sim.h_ground[:] = sim.on_ground[:, :, None]
    sim.h_fall[:] = sim.fall[:, :, None]


@pytest.mark.parametrize("name", ATKS)
def test_melee_matches_real_game(name):
    dx, dz, yaw, sprint, crit, armor, block, gap, vair = (float(x) for x in SCEN[name]["head"])
    want = TRACES[name]
    sim = DuelSim(1, Rules(platform_half=1000.0, armor_points=int(armor)))
    sim.reset(np.ones(1, bool), dist=4.0, lat=0)

    class AttackerFirst:
        # The harness attacks before the victim's next movement packet; pin that order.
        def integers(self, lo, hi, n):
            return np.zeros(n, np.int64)

    sim.rng = AttackerFirst()
    # Server-side fall of a victim that has not reported onGround for `vair` ticks.
    vy = 0.0
    for _ in range(int(max(vair, 2))):
        vy = (vy - 0.08) * 0.9800000190734863 if vair else -0.0784000015258789
    assert vy == pytest.approx(want["shadow"], abs=1e-12)
    idle = (_num(0), _num(0), _bool(0), _bool(0), _bool(0), _bool(0), _bool(0), _num(0), _num(0))
    atk = idle[:5] + (_bool(1), np.array([[False, bool(block)]])) + idle[7:]
    for k, hit in enumerate(want["hits"]):
        _place(sim, dx, dz, yaw, bool(crit))
        sim.health[:] = 20.0
        sim.shadow_vy[0, 1] = vy
        sim.srv_sprint[0, 0] = bool(sprint)
        sim.using[0, 1] = bool(block)
        sim.h_block[0, 1] = bool(block)
        sim.q_vel_f[:] = False
        sim.step(*atk)
        assert 20.0 - sim.health[0, 1] == pytest.approx(hit["dmg"], abs=1e-5), f"hit {k} damage"
        sent = sim.q_vel_f[0, 1].any()
        assert sent == (hit["vel"] is not None), f"hit {k} velocity packet"
        if sent:
            v = sim.q_vel[0, 1][sim.q_vel_f[0, 1]][0]
            assert np.rint(v * 8000).astype(int).tolist() == hit["vel"], f"hit {k} velocity"
        assert not sim.srv_sprint[0, 0]
        for _ in range(int(gap) - 1):
            sim.step(*idle)
    assert HIST > 2
