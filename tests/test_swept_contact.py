"""Metal swept contact (rs_swept_box.metal) for a thin box tongue moving fast past a thin box
wall: a USB-A plug tongue and its receptacle shell wall from a peg-insertion task board."""
import numpy as np
import pytest

mj = pytest.importorskip("mujoco")
from brazen.gpu_sim import RigidSim  # noqa: E402

PAIR = ("usb_tongue", "usb_wall")
SIZE = {"usb_tongue": [0.00525, 0.00092, 0.00425], "usb_wall": [0.00598, 0.00015, 0.007]}   # half sizes, m
CONTACT = dict(solref=[0.002, 1.0], solimp=[0.99, 0.999, 0.0002, 0.5, 2.0], friction=[0.4, 0.005, 0.0001])
PLUG_MASS, PLUG_INERTIA = 0.0054308974, [4.840008703463209e-07, 4.1378449928694713e-07, 1.0250057673641292e-07]


def usb_pair(timestep, quat):
    spec = mj.MjSpec()
    spec.option.timestep = timestep
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone = mj.mjtCone.mjCONE_ELLIPTIC
    spec.option.impratio = 10
    spec.option.gravity = [0, 0, 0]
    shell = spec.worldbody.add_body(name="shell")
    shell.add_freejoint()
    shell.explicitinertial = True
    shell.mass, shell.inertia = PLUG_MASS, PLUG_INERTIA
    for body, name in zip((spec.worldbody, shell), PAIR, strict=True):
        body.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, size=SIZE[name], **CONTACT)
    spec.geom(PAIR[0]).quat = quat
    return spec.compile()


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2], ids=["local", "board-yaw"])
def test_usb_sweep_keeps_real_hits_and_rejects_near_misses(yaw):
    quat = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
    model = usb_pair(0.002, quat)
    rotation = np.empty(9)
    mj.mju_quat2Mat(rotation, np.asarray(quat))
    rotation = rotation.reshape(3, 3)
    half = model.geom(PAIR[0]).size + model.geom(PAIR[1]).size
    qpos = np.tile(model.qpos0, (5, 1))
    qpos[:, 1] = -(half[1] + 0.165e-3)
    qpos[2, 0] = half[0] + 0.2e-3
    qpos[4, 1] = -half[1] + 0.05e-3
    qvel = np.zeros((5, 6))
    qvel[:, 1] = [0.10, 2.0, 2.0, -2.0, 0.0]
    qpos[:, :3] = qpos[:, :3] @ rotation.T
    qpos[:, 3:7] = quat
    qvel[:, :3] = qvel[:, :3] @ rotation.T
    ctrl = np.empty((5, 0))
    discrete = RigidSim(model, 5, model.body("shell").id)
    swept = RigidSim(model, 5, model.body("shell").id, swept_pair=PAIR)
    for sim in (discrete, swept):
        sim.set_state(qpos, qvel, ctrl)
        sim.step()

    discrete_y, swept_y = (sim.qpos[:, :3] @ rotation[:, 1] for sim in (discrete, swept))
    assert discrete_y[1] > half[1]
    assert discrete_y[0] + half[1] == pytest.approx(0.035e-3, abs=1e-7)
    np.testing.assert_allclose(swept_y[:2], -half[1], atol=0.02e-3, rtol=0)
    np.testing.assert_array_equal(swept.views()["ncontacts"][:4], [4, 4, 0, 0])
    np.testing.assert_array_equal(swept.views()["ncon_rows"][:4], [4, 4, 0, 0])
    assert swept.stats[4, 2] > 0
    np.testing.assert_array_equal(swept.qpos[2:], discrete.qpos[2:])
    np.testing.assert_array_equal(swept.qvel[2:], discrete.qvel[2:])
