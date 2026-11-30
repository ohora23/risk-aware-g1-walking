"""Acceptance check for the body12 footprint (written by the planner): it must cover the 12dof forearm reach."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mppi import body_points  # noqa: E402
from risk import RiskGrid  # noqa: E402
from run import BODY12  # noqa: E402
from sim import Obstacle  # noqa: E402

MARGIN = 0.12  # >= grid quantisation (res 0.1 -> up to 0.05 per axis) + contact gap


def lethal_at(surface_x, footprint, lethal):
    """Is a person whose front surface is surface_x ahead of the pelvis inside the lethal core for this footprint?"""
    person = Obstacle("person", "person", (surface_x + 0.25, 0.0), (0.25, 0.85), 10.0)
    g = RiskGrid.build([person], {"person": np.array(person.pos)}, center_xy=(0.0, 0.0), lethal=lethal)
    pts = body_points(np.zeros(1), np.zeros(1), np.zeros(1), footprint)
    return g.query(pts).max() >= 100


# forearms reach x = 0.37-0.38: a person surface at 0.40 m is touching distance -> must be lethal with body12
assert lethal_at(0.40, BODY12, MARGIN), "body12 must flag a person 0.40 m ahead (forearm reach 0.38)"
assert not lethal_at(0.40, [(0.0, 0.0)], 0.25), "sanity: the old pelvis+0.25 footprint misses it (the bug)"
assert not lethal_at(0.70, BODY12, MARGIN), "body12 must not block at 0.70 m"
# sideways: shoulder half width 0.18 + margin
side = Obstacle("p2", "person", (0.0, 0.18 + 0.05 + 0.25), (0.25, 0.85), 10.0)
g = RiskGrid.build([side], {"p2": np.array(side.pos)}, center_xy=(0, 0), lethal=MARGIN)
assert g.query(body_points(np.zeros(1), np.zeros(1), np.zeros(1), BODY12)).max() >= 100, "side contact not flagged"
print("test_body12 OK")
