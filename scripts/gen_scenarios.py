"""Scripted inputs replayed by both the real game (harness/java) and the simulator."""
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
