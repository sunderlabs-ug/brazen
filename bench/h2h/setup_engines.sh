#!/bin/sh
# The other engines of the head-to-head, each in its own venv under DIR (default output/h2h/engines),
# pinned to the versions of the 30 November 2026 run; then: run_all.py --venvs DIR.
#   mmm: mujoco-mac-metal (PyPI) and a clone of its repo for its own pendulum_scaling.py (--headline)
#   luc: lucidrains' MuJoCo Warp fork with the MLX backend (PyPI)
set -eu
DIR=${1:-output/h2h/engines}
mkdir -p "$DIR/src"
uv venv -q --python 3.12 "$DIR/mmm/.venv"
uv pip install -q --python "$DIR/mmm/.venv/bin/python" mujoco-mac-metal==0.4.0 mujoco==3.10.0 torch==2.9.1 numpy==2.5.5
uv venv -q --python 3.12 "$DIR/luc/.venv"
uv pip install -q --python "$DIR/luc/.venv/bin/python" 'mujoco_warp_lucidrains_fork[mlx]==0.0.7' mlx==0.32.5 \
    mujoco==4.0.1 warp-lang==1.19.0 numpy==2.5.5
[ -d "$DIR/src/mmm" ] || git clone -q https://github.com/keeeeenw/mujoco-mac-metal "$DIR/src/mmm"
git -C "$DIR/src/mmm" checkout -q b039f90
echo "engines in $DIR"
