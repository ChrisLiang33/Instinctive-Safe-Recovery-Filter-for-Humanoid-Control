# Shared settings of the scripts in this folder. Override any of them in your environment.
#
#   UNITREE_RL_MJLAB   a checkout of unitree_rl_mjlab, installed in the active Python environment
#   PYTHON             the Python of that environment
#   DATA               where clips, motions and state files go    (default: <repo>/data)

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA=${DATA:-$REPO/data}
PYTHON=${PYTHON:-python}
export PYTHONPATH=$REPO${PYTHONPATH:+:$PYTHONPATH}
export MUJOCO_GL=${MUJOCO_GL:-egl} WANDB_MODE=${WANDB_MODE:-disabled}
