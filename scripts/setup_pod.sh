#!/usr/bin/env bash
# One-time setup on a fresh Runpod pod (re-run after every pod restart: the container disk is wiped).
# Code, checkpoints and results live on the network volume (/workspace) and persist;
# the Python environment lives on fast local disk (/root/venv) because the network
# volume is slow with thousands of small files.
set -euo pipefail
if [ ! -x /root/venv/bin/python ]; then
  python -m venv --system-site-packages /root/venv   # reuse the image's CUDA PyTorch
fi
/root/venv/bin/pip install -q mujoco==4.0.1 mujoco-warp==4.0.1 gymnasium pyyaml tensorboard imageio \
  pillow matplotlib scikit-learn
/root/venv/bin/python -c "import mujoco, mujoco_warp, warp as wp, torch; wp.init(); \
print('mujoco', mujoco.__version__, '| warp', wp.__version__, '| cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
