"""Harder test conditions, a loop delay and a given floor grip, and a measure of how far planted points slip. Used by
evaluation/clips.py, pushes.py and hard_commands.py.

delay  add_latency(base, ms): the motors act on each command ms later. Sensing late and acting late add up to the same
       thing for the robot, so one number covers both: the controller reads the state at once, and its joint targets
       reach the motors ms later. ms is a whole number of 5 ms physics steps (the controller runs every 20 ms, the
       motors' PD loop every 5 ms). The controller's "last action" input stays what it sent, as on the robot.
grip   set_grip(base, mu): the sliding friction of the contacts that hold the robot up, the seven spheres of each sole
       and the hand balls. Their geoms outrank the floor in MuJoCo's contact priority, so their value alone sets the
       friction with the floor. The nominal robot has 0.6.
slip   Slide: per robot, how far a planted sole or ball moved sideways while the robot was in the three-point stance, m.
"""
import torch

GRIP_PARTS = ("foot", "hand_ball")             # in the geoms' names: the sole spheres and the hand balls
PLANTED = 0.003                                # m: a sole or ball this low is on the floor


def add_latency(base, ms):
  """Delays every action term's joint targets by ms: at each physics step the motors get the target the controller sent
  ms earlier. Returns the delay in physics steps."""
  sub = float(base.sim.mj_model.opt.timestep)
  lag = int(round(ms / 1000.0 / sub))
  assert abs(lag * sub * 1000.0 - ms) < 1e-6, f"{ms} ms is not a whole number of {sub * 1000:.0f} ms physics steps"
  if lag <= 0:
    return 0
  for term in base.action_manager._terms.values():
    inner = term.apply_actions
    queue = {}

    def apply(inner=inner, term=term, queue=queue):
      p = term._processed_actions
      if "q" not in queue:
        queue["q"] = p.unsqueeze(0).repeat(lag + 1, 1, 1)
      else:
        queue["q"] = torch.cat([queue["q"][1:], p.unsqueeze(0)])
      fresh = base.episode_length_buf == 0        # the first step of an episode: its first command fills the queue
      if bool(fresh.any()):
        queue["q"][:, fresh] = p[fresh]
      sent = term._processed_actions
      term._processed_actions = queue["q"][0]
      try:
        inner()
      finally:
        term._processed_actions = sent
    term.apply_actions = apply
  return lag


def set_grip(base, mu):
  """Sets the sliding friction of the soles and hand balls to mu for every robot. Returns the geoms' names."""
  import mujoco
  m = base.sim.mj_model
  ids, names = [], []
  for g in range(m.ngeom):
    name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    if name.startswith("robot/") and name.endswith("_collision") and any(p in name for p in GRIP_PARTS):
      ids.append(g)
      names.append(name)
  assert len(ids) == 16, f"expected 14 sole spheres and 2 balls, found {names}"
  fr = base.sim.model.geom_friction
  for g in ids:
    fr[:, g, 0] = mu
  assert all(int(m.geom_priority[g]) > 0 for g in ids), "a grip geom no longer outranks the floor"
  return names


class Slide:
  """The largest slip of a planted stance point per robot, m.

  When a sole or the lower ball comes down (PLANTED) while the robot is in the three-point stance (both soles and a ball
  within 1 cm of the floor), the material point of the body that is lowest is marked. While the part stays down, the
  slip is how far that same material point has moved sideways from its mark. A rocking sole or a rolling ball moves it
  little; a sliding one moves it by the slide. Call update(robot) every control step, then result()."""

  def __init__(self, sp, n, device, dt):
    self.sp, self.dt = sp, dt
    self.mark = torch.zeros(n, 4, 3, device=device)          # where each part's marked point was, world frame
    self.local = torch.zeros(n, 4, 3, device=device)         # the marked point in its link's frame
    self.shape = torch.zeros(n, 4, dtype=torch.long, device=device)
    self.on = torch.zeros(n, 4, dtype=torch.bool, device=device)
    self.worst = torch.zeros(n, 4, device=device)
    self.heights, self._k = [], 0                # every 10th step: the parts' heights in the stance

  def _lowest(self, ent):
    """Each part's lowest point: the points (n, 4, 3), the shapes they lie on (n, 4), and every shape's link pose."""
    from safe_recovery.tracker.barrier import _rot
    sp = self.sp
    pose = ent.data.body_link_pose_w[:, sp.body_idx][:, sp.link_of]                    # (n, shapes, 7)
    R = _rot(pose[..., 3:7])
    ends = pose[..., None, :3] + torch.einsum("nsij,sej->nsei", R, sp.ends)            # (n, shapes, 2, 3)
    ends = ends.clone()
    ends[..., 2] -= sp.radius[None, :, None]
    z = ends[..., 2].flatten(1)
    part = sp.part.repeat_interleave(2)
    pts, shp = [], []
    ar = torch.arange(z.shape[0], device=z.device)
    for k in range(4):
      i = torch.where(part == k, z, torch.full_like(z, float("inf"))).argmin(-1)
      pts.append(ends.flatten(1, 2)[ar, i])
      shp.append(i // 2)
    return torch.stack(pts, 1), torch.stack(shp, 1), pose, R

  def update(self, ent):
    from safe_recovery.tracker.barrier import STANCE_NEAR
    hts = self.sp.heights(ent)
    near = hts <= STANCE_NEAR
    stance = near[:, 0] & near[:, 1] & near[:, 2:].any(-1)
    lower = hts[:, 2] <= hts[:, 3]
    use = torch.stack([torch.ones_like(lower), torch.ones_like(lower), lower, ~lower], -1)
    down = (hts <= PLANTED) & use & stance.unsqueeze(-1)
    self._k += 1
    if self._k % 10 == 0:
      sel = near & use & stance.unsqueeze(-1)
      if bool(sel.any()):
        self.heights.append(hts[sel].float().cpu())
    p, shp, pose, R = self._lowest(ent)
    ar = torch.arange(p.shape[0], device=p.device)[:, None]
    new = down & ~self.on
    if bool(new.any()):
      x, Rk = pose[ar, shp, :3], R[ar, shp]                                             # (n, 4, 3), (n, 4, 3, 3)
      loc = (Rk.transpose(-1, -2) @ (p - x).unsqueeze(-1)).squeeze(-1)
      self.mark = torch.where(new.unsqueeze(-1), p, self.mark)
      self.local = torch.where(new.unsqueeze(-1), loc, self.local)
      self.shape = torch.where(new, shp, self.shape)
    self.on = down
    x, Rk = pose[ar, self.shape, :3], R[ar, self.shape]
    now = x + (Rk @ self.local.unsqueeze(-1)).squeeze(-1)
    d = (now[..., :2] - self.mark[..., :2]).norm(dim=-1)
    self.worst = torch.maximum(self.worst, torch.where(self.on, d, torch.zeros_like(d)))

  def result(self):
    """(n,): the largest slip over the parts and the run, m."""
    return self.worst.max(-1).values
