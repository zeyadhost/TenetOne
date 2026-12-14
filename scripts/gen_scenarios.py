"""Scripted inputs replayed by both the real game (harness/java) and the simulator."""
import math
import random

rng = random.Random(189)
def move(name, ticks):
    print("MOVE", name, len(ticks))
    for t in ticks:
        print(*t)
move("walk", [(1, 0, 0, 0, 0)] * 30)
move("sprint", [(1, 0, 0, 1, 0)] * 40)
move("sprintjump", [(1, 0, 1, 1, 0)] * 50)
move("strafe45", [(1, 1, 0, 1, 30)] * 30 + [(1, -1, 1, 1, 30)] * 30)
move("wtap", ([(1, 0, 0, 1, -70)] * 6 + [(0, 0, 0, 1, -70)] * 2) * 6)
move("stap", ([(1, 0, 0, 1, 110)] * 6 + [(-1, 0, 0, 1, 110)] * 2) * 6)
move("jumpstop", [(1, 0, 1, 1, 200)] * 14 + [(0, 0, 0, 0, 200)] * 30)
for i in range(8):
    seq, yaw = [], rng.uniform(-180, 180)
    while len(seq) < 60:
        k = (rng.choice([-1, 0, 1, 1, 1]), rng.choice([-1, 0, 0, 1]), int(rng.random() < 0.3), int(rng.random() < 0.8))
        for _ in range(rng.randint(1, 8)):
            yaw += rng.uniform(-25, 25)
            seq.append(k + (round(yaw, 3),))
    move(f"rand{i}", seq[:60])
# ATK name dx dz yaw sprint crit armor block gap vair
atk = lambda *a: print("ATK", *a)
atk("plain", 0, 2, 180, 0, 0, 0, 0, 9, 0)
atk("plain_gap10", 0, 2, 180, 0, 0, 0, 0, 10, 0)
atk("sprint", 0, 2, 180, 1, 0, 0, 0, 10, 0)
atk("sprint_diag", 1.5, -1.5, 37.5, 1, 0, 0, 0, 10, 0)
atk("crit", 2, 0, 90, 0, 1, 0, 0, 10, 0)
atk("crit_sprint_armor", -1, 2, 200, 1, 1, 20, 0, 10, 0)
atk("armor", 0, 2, 180, 0, 0, 20, 0, 10, 0)
atk("block", 0, 2, 180, 0, 0, 0, 1, 10, 0)
atk("block_armor_sprint", 2, 1, 110, 1, 0, 20, 1, 10, 0)
for k in (3, 6, 10):
    atk(f"victim_air{k}", 0, 2, 180, 1, 0, 0, 0, 10, k)


# Block worlds: BMOVE name ticks blocks startX startY startZ, block lines, then
# "fwd strafe jump sprint yaw sneak" per tick. Feet height 0 is the top of block y=-1.
def bmove(name, blocks, start, ticks):
    blocks = sorted(set(blocks))
    print("BMOVE", name, len(ticks), len(blocks), *start)
    for b in blocks:
        print(*b)
    for t in ticks:
        print(*t)
strip = [(0, -1, z) for z in range(0, 6)]
slab = [(x, -1, z) for x in range(-3, 4) for z in range(-3, 4)]
bmove("b_walk_off", strip, (0.5, 0, 0.5), [(1, 0, 0, 0, 0, 0)] * 60)
bmove("b_sprintjump_off", strip, (0.5, 0, 0.5), [(1, 0, 1, 1, 0, 0)] * 60)
bmove("b_sneak_edge", strip, (0.5, 0, 0.5), [(1, 0, 0, 0, 0, 1)] * 120)
bmove("b_sneak_edge_diag", strip, (0.5, 0, 0.5), [(1, 0, 0, 0, -33.3, 1)] * 60 + [(1, 1, 0, 0, 21.7, 1)] * 80)
bmove("b_sneak_back_bridge", strip, (0.5, 0, 0.5), [(-1, 0, 0, 0, 180, 1)] * 110 + [(-1, 1, 0, 0, 135, 1)] * 40)
bmove("b_unsneak_at_edge", strip, (0.5, 0, 4.5), [(1, 0, 0, 0, 0, 1)] * 40 + [(1, 0, 0, 0, 0, 0)] * 30)
bmove("b_wall", slab + [(x, y, 3) for x in range(-3, 4) for y in (0, 1)], (0.5, 0, 0.5), [(1, 0, 0, 1, -30, 0)] * 40 + [(1, 0, 1, 1, 40, 0)] * 30)
bmove("b_step_block", slab + [(0, 0, 2)], (0.5, 0, 0.5), [(1, 0, 0, 1, 0, 0)] * 15 + [(1, 0, 1, 1, 0, 0)] * 30)
bmove("b_stairs", slab + [(x, 0, 1) for x in range(-3, 4)] + [(x, y, 2) for x in range(-3, 4) for y in (0, 1)]
      + [(x, y, 3) for x in range(-3, 4) for y in (0, 1, 2)], (0.5, 0, -1.5), [(1, 0, 1, 1, 0, 0)] * 70)
bmove("b_ceiling", slab + [(x, 2, z) for x in range(-3, 4) for z in range(0, 4)], (0.5, 0, -2.5), [(1, 0, 1, 1, 0, 0)] * 50)
bmove("b_gap_jump", strip[:3] + [(0, -1, 6), (0, -1, 7), (0, -1, 8)], (0.5, 0, 0.5), [(1, 0, 0, 1, 0, 0)] * 6 + [(1, 0, 1, 1, 0, 0)] * 40)
for i in range(10):
    blocks = []
    for x in range(-5, 6):
        for z in range(-5, 6):
            h = rng.choice([-9, 0, 0, 0, 0, 1, 1, 2]) if (x, z) != (0, 0) else 0
            blocks += [(x, y - 1, z) for y in range(h + 1)] if h >= 0 else []
            if rng.random() < 0.06:
                blocks.append((x, max(h, 0) + 2, z))
    seq, yaw = [], rng.uniform(-180, 180)
    while len(seq) < 120:
        k = (rng.choice([-1, 0, 1, 1, 1]), rng.choice([-1, 0, 0, 1]), int(rng.random() < 0.35), int(rng.random() < 0.7))
        sneak = int(rng.random() < 0.3)
        for _ in range(rng.randint(1, 10)):
            yaw += rng.uniform(-25, 25)
            seq.append(k + (round(yaw, 3), sneak))
    bmove(f"b_rand{i}", blocks, (0.5, 0, 0.5), seq[:120])


# PLACE name blocks x y z yaw pitch sneak, then block lines: one right click holding a block.
def place(name, blocks, pos, yaw, pitch, sneak):
    blocks = sorted(set(blocks))
    print("PLACE", name, len(blocks), *pos, yaw, pitch, sneak)
    for b in blocks:
        print(*b)
place("p_own_feet", slab, (0.5, 0, 0.5), 0, 90, 0)
place("p_floor_ahead", slab, (0.5, 0, 0.5), 0, 45, 0)
place("p_bridge_back", strip, (0.5, 0, 5.7), 180, 78, 1)
place("p_bridge_top_face", strip, (0.5, 0, 5.75), 180, 81.5, 1)
place("p_bridge_side_face", strip, (0.5, 0, 6.25), 180, 83, 1)
place("p_bridge_overhang_miss", strip, (0.5, 0, 6.25), 180, 60, 1)
place("p_tower_midjump", slab, (0.5, 1.2, 0.5), 0, 90, 0)
place("p_out_of_reach", slab, (0.5, 3.2, 0.5), 0, 90, 0)
place("p_sky", slab, (0.5, 0, 0.5), 0, -60, 0)
for i in range(150):
    blocks = [(x, y, z) for x in range(-3, 4) for z in range(-3, 4) for y in range(-1, rng.choice([-1, 0, 0, 0, 1, 2]))]
    blocks += [(0, -1, 0)]
    pos = (round(rng.uniform(0.31, 0.69), 3), round(rng.choice([0, 0, 0.42, 0.75, 1.1, 1.25]), 3), round(rng.uniform(0.31, 0.69), 3))
    place(f"p_rand{i}", blocks, pos, round(rng.uniform(-180, 180), 2), round(rng.triangular(-40, 90, 70), 2), rng.randint(0, 1))
# Backward bridging poses: sneaking past the end of a strip, looking back and down at its last block.
for i in range(150):
    pos = (round(rng.uniform(0.25, 0.75), 3), 0, round(rng.uniform(5.7, 6.29), 3))
    place(f"p_edge{i}", strip, pos, round(180 + rng.uniform(-50, 50), 2), round(rng.uniform(55, 90), 2), rng.randint(0, 1))
# The side face of the last block is a thin band from there; aim into it and just around it.
for i in range(80):
    over, eye = rng.uniform(0.02, 0.29), 1.54 if i % 4 else 1.62
    pitch = math.degrees(math.atan2(eye + rng.uniform(-0.15, 1.15), over))
    place(f"p_side{i}", strip, (round(0.5 + rng.uniform(-0.2, 0.2), 3), 0, round(6 + over, 3)),
          round(180 + rng.uniform(-25, 25), 2), round(pitch, 2), int(i % 4 != 0))
