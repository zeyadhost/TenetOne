"""Block placement rules that the single-click golden traces cannot cover."""
import numpy as np

from mcpvp.sim.duel import DuelSim, Rules
from mcpvp.sim.world import box_at

FLOOR = [[x, -1, z] for x in range(-3, 4) for z in range(-3, 4)]
FAR = (10.5, 0.0, 10.5)


def make(blocks=64, other=FAR):
    """Player 0 at the centre of a 7x7 floor looking down ahead of its feet; player 1 at `other`."""
    sim = DuelSim(1, Rules(voxel=True, void_y=-1e9, blocks=blocks, max_ticks=10**6))
    sim.reset(np.ones(1, bool), dist=4.0, lat=0)
    sim.world.occ[:] = False
    sim.world.set(0, np.array(FLOOR + [[10, -1, 10]]))
    sim.pos[0] = ((0.5, 0.0, 0.5), other)
    sim.mot[:] = (0.0, -0.0784000015258789, 0.0)
    sim.yaw[:], sim.pitch[:] = 0.0, 0.0
    sim.pitch[0, 0] = 45.0          # eye 1.62 up, so the ray lands on the floor 1.62 blocks ahead: cell z=2
    sim.h_pos[:] = sim.pos[:, :, None, :]
    sim.bb_lo, sim.bb_hi = box_at(sim.pos)
    return sim


def click(sim, use=True, slot=1, attack=False):
    z, off = np.zeros((1, 2)), np.zeros((1, 2), bool)
    sim.step(z, z, off, off, off, np.array([[attack, False]]), np.array([[use, False]]), z, z,
             slot=np.array([[slot, 0]], np.int8))
    return bool(sim.ev["place"][0, 0])


def placed(sim):
    return sim.world.solid(np.zeros(1, np.int64), np.array([[[0, 0, 2]]]))[0, 0]


def test_right_click_with_blocks_places_and_spends_one():
    sim = make()
    assert click(sim) and placed(sim)
    assert sim.blocks_left[0].tolist() == [63, 64]


def test_sword_in_hand_blocks_instead_of_placing():
    sim = make()
    assert not click(sim, slot=0) and not placed(sim)
    assert sim.using[0, 0] and sim.blocks_left[0, 0] == 64


def test_empty_stack_places_nothing():
    sim = make(blocks=0)
    assert not click(sim) and not placed(sim)


def test_other_player_standing_in_the_cell_refuses_placement():
    # World.checkNoEntityCollision counts every living entity, not only the placer.
    sim = make(other=(0.5, 0.0, 2.5))
    assert not click(sim) and not placed(sim)
    assert sim.blocks_left[0, 0] == 64


def test_held_button_repeats_on_the_right_click_delay():
    sim = make()
    ticks = [click(sim) for _ in range(2 * sim.r.use_delay + 1)]
    # Each placement raises the target by one block, so every allowed click places again.
    assert [i for i, p in enumerate(ticks) if p] == [0, sim.r.use_delay, 2 * sim.r.use_delay]


def test_fresh_press_is_not_held_back_by_the_delay():
    sim = make()
    assert click(sim)
    assert not click(sim, use=False)
    assert click(sim)


def test_hitting_with_blocks_in_hand_deals_fist_damage():
    sim = make(other=(0.5, 0.0, 2.5))
    sim.pitch[0, 0] = 0.0
    click(sim, use=False, attack=True)
    assert sim.r.max_health - sim.health[0, 1] == sim.r.fist_damage
