"""Writes the student as ONNX files for a robot's deploy loop and checks them against an exported bundle.

    python -m safe_recovery.student.export_onnx <bundle folder> <out folder> <student.pt>

<bundle folder> comes from student/export.py. <student.pt> is the training checkpoint that bundle was exported from (for
example student_2000.pt), not the TorchScript student.pt inside the bundle.

<out folder>/policy.onnx is the network alone:
  inputs   obs_window  float32 [batch, 5, 127]  the last 5 readings, oldest first, raw (add no noise). On the first tick
                                                the window is that reading repeated
           latch       float32 [batch, 1]       the latch bit before this tick, 0 or 1
  outputs  action      float32 [batch, 23]      joint targets = offset + scale * action (bundle.json), not clipped
           h_hat       float32 [batch, 1]       the student's safety value, h < 0 safe
Here the latch rule stays in your code. See student/runtime.py.

<out folder>/policy_deploy.onnx is one tick for one robot with the latch rule inside. It suits a runner that feeds
inputs by name and takes output 0 as the action:
  inputs   obs         float32 [1, 635]  the 5-tick window flattened tick by tick, oldest first
           latch       float32 [1, 1]    the latch bit before this tick, 0 at the start and after the operator's reset
  outputs  action      float32 [1, 23]   the action to send. On the flip tick it is already the one with the bit on
           h_hat       float32 [1, 1]
           latch_out   float32 [1, 1]    the latch bit after this tick: feed it back as latch on the next tick
latch_h from the bundle's runtime.json is fixed inside this file, and latch_ticks must be 1.

<out folder>/policy_onnx.json holds the shapes and the results of the checks: policy.onnx against the TorchScript
network on random windows, and both files with the latch rule against the bundle's samples.npz. The checks run on ONNX's
reference evaluator, so onnxruntime is not needed.
"""
import json
import os
import sys

import numpy as np


def main():
  import torch
  import onnx
  from onnx.reference import ReferenceEvaluator
  from safe_recovery.student.policy import load
  F = os.path.abspath(sys.argv[1])
  OUT = os.path.abspath(sys.argv[2])
  os.makedirs(OUT, exist_ok=True)
  net, ck = load(os.path.abspath(sys.argv[3]), "cpu")

  class Policy(torch.nn.Module):
    def __init__(self, net):
      super().__init__()
      self.net = net

    def forward(self, obs_window, latch):
      a, h = self.net(obs_window, latch[:, 0])
      return a, h.unsqueeze(-1)

  pol = Policy(net).eval()
  K, N = int(ck["k"]), int(ck["n_obs"])
  path = os.path.join(OUT, "policy.onnx")
  ex = (torch.zeros(1, K, N), torch.zeros(1, 1))
  kw = dict(input_names=["obs_window", "latch"], output_names=["action", "h_hat"], opset_version=17,
            dynamic_axes={"obs_window": {0: "batch"}, "latch": {0: "batch"}, "action": {0: "batch"}, "h_hat": {0: "batch"}})
  try:
    torch.onnx.export(pol, ex, path, dynamo=False, **kw)
  except TypeError:
    torch.onnx.export(pol, ex, path, **kw)
  model = onnx.load(path)
  onnx.checker.check_model(model)
  for p in model.graph.input:
    print("input", p.name, [d.dim_param or d.dim_value for d in p.type.tensor_type.shape.dim])
  for p in model.graph.output:
    print("output", p.name, [d.dim_param or d.dim_value for d in p.type.tensor_type.shape.dim])
  ev = ReferenceEvaluator(model)
  ts = torch.jit.load(os.path.join(F, "student.pt")).eval()

  # check 1: random windows and both bits, against the TorchScript network
  g = torch.Generator().manual_seed(0)
  z = np.load(os.path.join(F, "samples.npz"))
  S = {k: z[k] for k in z.files}
  rd = torch.as_tensor(S["reading"].reshape(-1, N))
  mu, sd = rd.mean(0), rd.std(0) + 1e-3
  worst = [0.0, 0.0]
  for bit in (0.0, 1.0):
    w = mu + sd * torch.randn(512, K, N, generator=g)
    b = torch.full((512, 1), bit)
    a_o, h_o = ev.run(None, {"obs_window": w.numpy().astype(np.float32), "latch": b.numpy().astype(np.float32)})
    with torch.no_grad():
      a_t, h_t = ts(w, b[:, 0] > 0.5)
    worst[0] = max(worst[0], float(np.abs(a_o - a_t.numpy()).max()))
    worst[1] = max(worst[1], float(np.abs(h_o[:, 0] - h_t.numpy()).max()))
  print(f"policy.onnx vs TorchScript on 1,024 random windows: action {worst[0]:.2e}, h {worst[1]:.2e}", flush=True)

  # check 2: the bundle's samples, run from the first tick with the latch rule around policy.onnx
  cfg = json.load(open(os.path.join(F, "runtime.json")))
  thr, ticks = float(cfg["latch_h"]), int(cfg["latch_ticks"])
  da = dh = 0.0
  dbit = 0
  for i in range(S["reading"].shape[0]):
    win, bit, run = None, 0.0, 0
    for s in range(S["reading"].shape[1]):
      x = S["reading"][i, s].astype(np.float32)
      win = np.repeat(x[None], K, 0) if win is None else np.concatenate([win[1:], x[None]], 0)
      a, h = ev.run(None, {"obs_window": win[None], "latch": np.array([[bit]], np.float32)})
      h = float(h[0, 0])
      run = run + 1 if h >= thr else 0
      if bit == 0.0 and run >= ticks:
        bit = 1.0
        a, _ = ev.run(None, {"obs_window": win[None], "latch": np.array([[1.0]], np.float32)})
      da = max(da, float(np.abs(a[0] - S["action"][i, s]).max()))
      dh = max(dh, abs(h - float(S["h"][i, s])))
      dbit += int(bool(bit) != bool(S["bit"][i, s]))
  print(f"policy.onnx with the latch rule vs the simulator's samples: action {da:.2e}, h {dh:.2e}, "
        f"bit disagreements {dbit}", flush=True)
  print(f"wrote {path}", flush=True)

  # the deploy file: one tick with the latch rule inside. A longer latch_ticks would need a counter as extra state
  thr_t = torch.tensor(thr)
  assert ticks == 1, "policy_deploy.onnx only holds the rule with latch_ticks = 1"

  class Tick(torch.nn.Module):
    def __init__(self, net):
      super().__init__()
      self.net = net

    def forward(self, obs, latch):
      w = obs.view(1, K, N)
      a_b, h_b = self.net(w, latch[:, 0])
      a_1, _ = self.net(w, torch.ones_like(latch[:, 0]))
      out = torch.maximum(latch, (h_b.unsqueeze(-1) >= thr_t).float())
      a = torch.where(out > 0.5, a_1, a_b)
      return a, h_b.unsqueeze(-1), out

  dpath = os.path.join(OUT, "policy_deploy.onnx")
  try:
    torch.onnx.export(Tick(net).eval(), (torch.zeros(1, K * N), torch.zeros(1, 1)), dpath, dynamo=False, opset_version=17,
                      input_names=["obs", "latch"], output_names=["action", "h_hat", "latch_out"])
  except TypeError:
    torch.onnx.export(Tick(net).eval(), (torch.zeros(1, K * N), torch.zeros(1, 1)), dpath, opset_version=17,
                      input_names=["obs", "latch"], output_names=["action", "h_hat", "latch_out"])
  dm = onnx.load(dpath)
  onnx.checker.check_model(dm)
  for p in list(dm.graph.input) + list(dm.graph.output):
    print("deploy", p.name, [d.dim_param or d.dim_value for d in p.type.tensor_type.shape.dim])
  dev = ReferenceEvaluator(dm)
  da2 = dh2 = 0.0
  dbit2 = 0
  for i in range(S["reading"].shape[0]):
    win, bit = None, 0.0
    for s in range(S["reading"].shape[1]):
      x = S["reading"][i, s].astype(np.float32)
      win = np.repeat(x[None], K, 0) if win is None else np.concatenate([win[1:], x[None]], 0)
      a, h, b = dev.run(None, {"obs": win.reshape(1, -1), "latch": np.array([[bit]], np.float32)})
      bit = float(b[0, 0])
      da2 = max(da2, float(np.abs(a[0] - S["action"][i, s]).max()))
      dh2 = max(dh2, abs(float(h[0, 0]) - float(S["h"][i, s])))
      dbit2 += int(bool(bit) != bool(S["bit"][i, s]))
  print(f"policy_deploy.onnx vs the simulator's samples: action {da2:.2e}, h {dh2:.2e}, bit disagreements {dbit2}", flush=True)
  json.dump(dict(policy=dict(file="policy.onnx", opset=17, inputs=dict(obs_window=["batch", K, N], latch=["batch", 1]),
                             outputs=dict(action=["batch", 23], h_hat=["batch", 1]),
                             checks=dict(vs_torchscript=dict(action=worst[0], h=worst[1]),
                                         vs_samples=dict(action=da, h=dh, bit_disagreements=dbit))),
                 deploy=dict(file="policy_deploy.onnx", opset=17, inputs=dict(obs=[1, K * N], latch=[1, 1]),
                             outputs=dict(action=[1, 23], h_hat=[1, 1], latch_out=[1, 1]), latch_h=thr, latch_ticks=ticks,
                             checks=dict(vs_samples=dict(action=da2, h=dh2, bit_disagreements=dbit2))),
                 source=dict(student=os.path.basename(sys.argv[3]))),
            open(os.path.join(OUT, "policy_onnx.json"), "w"), indent=1)
  print(f"wrote {dpath}", flush=True)


if __name__ == "__main__":
  main()
