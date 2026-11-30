# Scenes

Self-contained MJCF models and recorded MuJoCo states for the benchmark (`bench/`) and the
tests. Each `model.xml` loads with `mujoco.MjModel.from_xml_path` and its meshes in `assets/`.

The models were exported from the scenes the solver was developed on: MuJoCo `MjSpec.to_xml()`
of the original model, with run-time model edits written back, visual-only meshes, sensors and
unused materials removed, and every body's inertia made explicit. `to_xml` writes 6 significant
digits, so these files differ from the originals at that resolution; they are the reference for
both sides of every comparison. The recorded states (`*.npz`) come from episodes in the original
models (exported with MuJoCo 3.10.0) and serve as initial conditions.

| Directory | Contents | Robot model source and license |
|---|---|---|
| `nist_round_8` | Franka Panda + Franka Hand over a peg-insertion task board, 8 mm round peg; mocap board with hinged gears. `bench_board.npz`: 284 states of a scripted pick from the board and insertion; `episode_in_hand.npz`: insertion from in-hand. | Panda and hand: MuJoCo Menagerie `franka_emika_panda` (rev 8161bba), Apache-2.0, `LICENSE.franka_emika_panda`. Board and parts: primitives built from the dimensions of the NIST Assembly Task Board 1 documentation (assembly instructions v4 and the task-board STL package, nist.gov), US-government works; no NIST CAD files are included. |
| `pickplace_panda` | Panda + Robotiq 2F-85 with a free cylinder part and a tote. `bench.npz`: states of a pick-and-place episode; `episode_7001.npz`: qpos of the same episode. | Panda: Menagerie `franka_emika_panda`, Apache-2.0. 2F-85: Menagerie `robotiq_2f85` (rev 8161bba), BSD-2-Clause, `LICENSE.robotiq_2f85`. |
| `go2` | Unitree Go2 with joint PD servos (torque limits from Unitree's URDF) and a ball. `bench_stand.npz`, `bench_trot.npz`: standing and trotting states. | Menagerie `unitree_go2` (rev 8161bba), BSD-3-Clause, `LICENSE.unitree_go2`. No meshes (collision is primitive). |

Test-only data in `tests/data/`: `rigs/` (peg-in-hole rigs, primitives and inline meshes, no
third-party assets) and `go2w_course/` (Unitree Go2-W from `unitreerobotics/unitree_mujoco` rev
4134cb5, BSD-3-Clause, `LICENSE.go2w`, on a generated heightfield course, with recorded states).
