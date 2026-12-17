"""Write a blank safety map, to bootstrap the pipeline before the first real map exists.

    python -m safe_recovery.safety_map.blank_map blank_map.pt

Several scripts take a `--map` only for its inputs: the base tracker's tests, the collection of states, and the training of
the backup policy, which reads the floor gaps and the momentum but never h. This file has the input layout of a real map
(safety_map/train.py) and an untrained network, so those stages can run first. Its h means nothing. Never train a tracker on it
or drive a switch with it.
"""
import sys

import numpy as np
import torch

from safe_recovery.safety_map.features import block_mirror, mirror_matrix
from safe_recovery.safety_map.train import MapH, Net


def main(out):
  torch.manual_seed(0)
  P = block_mirror(mirror_matrix(33), np.array([1, 0]), np.ones(2))
  model = MapH(Net(34), np.zeros(34), np.ones(34), P, 34)
  model.floor_h = 10.0
  torch.jit.script(model.eval()).save(out)
  print(f"saved {out}: a blank map with {P.shape[0]} inputs; its h means nothing")


if __name__ == "__main__":
  if len(sys.argv) != 2:
    raise SystemExit(__doc__)
  main(sys.argv[1])
