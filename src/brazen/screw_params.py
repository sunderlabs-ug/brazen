"""Parameters of a screw chain's engagement state machine for the step kernels (rs_screw.metal):
a threaded part on a chain of six joints (x, y, z, rx, ry, rz), the axial hinge carrying the
thread friction, switchable JOINT equalities (the screw coupling, then the axis locks), and
optionally an engaged-only joint limit on the axial hinge (e.g. a bayonet slot end)."""
from dataclasses import dataclass


@dataclass(frozen=True)
class ScrewParams:
    qadr: tuple            # qpos addresses of the chain joints x, y, z, rx, ry, rz (theta)
    axial_dof: int         # dof of the axial hinge (its friction loss switches with engagement)
    eqs: tuple             # equality ids: the screw first, then the axis locks (same count for every chain)
    a0: float              # axial height at theta = 0
    lead: float            # m per rad
    fold: int              # symmetry steps per turn
    engage_below: float    # engage at or below this height ...
    on_axis: float         # ... with the axis this close to the mate's
    release_theta: float
    friction: float        # axial-hinge friction loss while engaged (N m)
    stop_link: int = -1    # link of the axial hinge when engagement also switches on its joint limit
