"""Pick the hard states: the states that two earlier backup policies both failed to catch.

    python planner/python/hard_states.py <labels a.npz> <labels b.npz> <snapshots.npz> <out.npz> [--first-episode 5]
        [--per-episode 40] [--z-min 0.4] [--cap 0]

The two label files come from `label.py label` in safe_recovery/safety_map, run once per backup policy on the same
pools with the same seed, so that their rows are the same states. A state is hard when neither policy holds the stance
still at the end of its run and the pelvis is at --z-min or higher; below that the robot is near the floor already.
<snapshots.npz> is any file in the format of snapshots_to_starts.py with the same robot; only its joint names and time
step are read.

The output is a file for snapshots_to_starts.py. The order puts the most upright states first (pelvis at 0.6 m and up,
then 0.5 to 0.6 m, then the rest). Within a height band the states of one run stay together and in time, so the planner
can hand a plan to the next state of the same run. Runs are packed into episodes of at most --per-episode states. The
pelvis's x and y are set to zero, since the planner's floor is the same everywhere. For the record the file also keeps
the row in the label files, the pelvis height, both times to a forbidden contact, and the source.
"""
import argparse

import numpy as np


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("v1", help="the labels of the first backup policy (.npz)")
  ap.add_argument("v2", help="the labels of the second backup policy on the same states (.npz)")
  ap.add_argument("snapshots", help="a snapshots file of the same robot, for its joint names and time step (.npz)")
  ap.add_argument("out", help="the snapshots file to write (.npz)")
  ap.add_argument("--first-episode", type=int, default=5, help="the number of the first episode")
  ap.add_argument("--per-episode", type=int, default=40, help="the most states in an episode")
  ap.add_argument("--z-min", type=float, default=0.4, help="m: the lowest pelvis height to keep")
  ap.add_argument("--cap", type=int, default=0, help="keep at most this many states, the most upright first (0: all)")
  a = ap.parse_args()
  d1, d2 = np.load(a.v1), np.load(a.v2)
  sn = np.load(a.snapshots)
  assert (d1["state"] == d2["state"]).all(), "the two label files are not of the same states"
  z = d1["z"]
  hard = ~d1["held"] & ~d2["held"] & (z >= a.z_min)
  band = np.where(z >= 0.6, 0, np.where(z >= 0.5, 1, 2))
  print(f"{len(z)} states; the first policy fails from {int((~d1['held']).sum())}, the second from {int((~d2['held']).sum())}, both from {int((~d1['held'] & ~d2['held']).sum())}; "
        f"both, with the pelvis at {a.z_min} m or higher: {int(hard.sum())} "
        f"(0.6 m up {int((hard & (band == 0)).sum())}, 0.5-0.6 {int((hard & (band == 1)).sum())}, lower {int((hard & (band == 2)).sum())})")
  run = d1["episode"]
  # by height band, then by run; the states of a run within a band in time
  rows = []
  for b in (0, 1, 2):
    for r in np.unique(run[hard & (band == b)]):
      idx = np.flatnonzero(hard & (run == r) & (band == b))
      idx = idx[np.argsort(d1["snapshot"][idx], kind="stable")]
      rows += [idx[k:k + a.per_episode] for k in range(0, len(idx), a.per_episode)]     # a long run is cut into pieces
  order = np.concatenate(rows)
  if a.cap:
    order = order[:a.cap]
  # pack the pieces into episodes: a piece stays whole, and a new episode starts when the next piece would overflow
  episode = np.zeros(len(order), np.int64)
  e, filled, pos = a.first_episode, 0, 0
  for idx in rows:
    n = min(len(idx), len(order) - pos)
    if n <= 0:
      break
    if filled and filled + n > a.per_episode:
      e, filled = e + 1, 0
    episode[pos:pos + n] = e
    filled += n
    pos += n
  s = d1["state"][order].astype(np.float64)
  root = s[:, 0:3].copy()
  root[:, :2] = 0.0
  clips, clip_id = np.unique(d1["clip"][order], return_inverse=True)
  np.savez_compressed(a.out, joint_names=sn["joint_names"], clips=clips, clip_id=clip_id, step_dt=sn["step_dt"], episode=episode,
                      robot=(run[order] % 1_000_000), snapshot=d1["snapshot"][order], clip_step=np.zeros(len(order), np.int64), episode_step=d1["snapshot"][order],
                      lost_for=np.zeros(len(order)), root_pos=root, root_quat=s[:, 3:7], root_lin_vel_w=s[:, 7:10], root_ang_vel_w=s[:, 10:13],
                      joint_pos=s[:, 13:36], joint_vel=s[:, 36:59], row=order, z=z[order], t_touch_v1=d1["t_touch"][order], t_touch_v2=d2["t_touch"][order],
                      source=d1["source"][order], source_names=d1["source_names"])
  print(f"saved {a.out}: {len(order)} states in episodes {a.first_episode} to {episode.max()} ({episode.max() - a.first_episode + 1} episodes); "
        f"fall clips {np.mean([str(c).startswith('fallAndGetUp') for c in d1['clip'][order]]):.2f} of them")


if __name__ == "__main__":
  main()
