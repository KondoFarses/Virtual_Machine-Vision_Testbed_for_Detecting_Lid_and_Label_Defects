"""Optional PyTorch backend: a small CoordConv CNN with two heads (absent? / measurement).

NOTE: written for PyTorch >= 2.0. It was NOT executed in the environment where the project was prepared
(PyTorch was not installed there); it passes a syntax check only. The sklearn backend is the one covered
by the test-suite. Run ``python main.py train --backend torch --scenes 50 --epochs 2`` once as a smoke test.

Why CoordConv + Flatten: the lid offset is a *position*. Plain convolutions are translation-invariant and
global pooling throws position away, so two constant coordinate channels are appended to the input and the
head keeps the spatial layout (Flatten instead of global pooling).
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from .ml import BaseNN

try:
    import torch
    from torch import nn
except ImportError as exc:  # pragma: no cover
    raise ImportError("The 'torch' backend needs PyTorch: pip install torch") from exc

log = logging.getLogger(__name__)


class _Net(nn.Module):
    def __init__(self, size: int):
        super().__init__()
        if size % 16:
            raise ValueError("ml.image_size must be divisible by 16 for the torch backend")

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, stride=2, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        f = size // 16
        self.body = nn.Sequential(block(3, 16), block(16, 32), block(32, 64), block(64, 64), nn.Flatten(),
                                  nn.Linear(64 * f * f, 128), nn.ReLU(), nn.Dropout(0.2), nn.Linear(128, 2))

    def forward(self, x):                                   # x: (B, 1, H, W)
        b, _, h, w = x.shape
        ys = torch.linspace(-1, 1, h, device=x.device).view(1, 1, h, 1).expand(b, 1, h, w)
        xs = torch.linspace(-1, 1, w, device=x.device).view(1, 1, 1, w).expand(b, 1, h, w)
        return self.body(torch.cat([x, ys, xs], dim=1))     # out[:, 0] = "absent" logit, out[:, 1] = scaled measurement


class TorchCNN(BaseNN):
    backend = "torch"

    def __init__(self, cfg, seed=0):
        super().__init__(cfg, seed)
        size = int(cfg["ml"]["image_size"])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.top_net = _Net(size).to(self.device)
        self.side_net = _Net(size).to(self.device)

    def _train_one(self, net, opt, X, absent, meas, mask):
        n, bs = len(X), int(self.cfg["ml"]["batch_size"])
        net.train()
        perm = torch.randperm(n)
        total = 0.0
        for s in range(0, n, bs):
            idx = perm[s:s + bs]
            if len(idx) < 2:                                 # BatchNorm needs >= 2 samples
                continue
            out = net(X[idx])
            l_cls = nn.functional.binary_cross_entropy_with_logits(out[:, 0], absent[idx])
            l_reg = (nn.functional.smooth_l1_loss(out[:, 1], meas[idx], reduction="none") * mask[idx]).sum() / mask[idx].sum().clamp(min=1.0)
            loss = l_cls + 5.0 * l_reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss) * len(idx)
        return total / max(n, 1)

    def fit(self, stream, scenes=None, epochs=None):
        torch.manual_seed(self.seed)
        ml = self.cfg["ml"]
        n_sc, n_ep = int(scenes or ml["train_scenes_per_epoch"]), int(epochs or ml["epochs"])
        dev = self.device
        lr = float(ml["learning_rate"])
        opt_t = torch.optim.Adam(self.top_net.parameters(), lr=lr)
        opt_s = torch.optim.Adam(self.side_net.parameters(), lr=lr)
        for ep in range(n_ep):                               # NEW scenes every epoch (on-the-fly generation)
            xt, xs, a_t, off, a_s, ang = self._collect(stream(ep, n_sc))
            T = lambda a: torch.tensor(np.asarray(a, np.float32), device=dev)
            Xt, Xs = T(xt)[:, None], T(xs)[:, None]
            m_t, m_s = T(~a_t), T(~a_s)
            r_t = T(np.nan_to_num(off / ml["regression_scale_rel"]))
            r_s = T(np.nan_to_num(ang / ml["regression_scale_deg"]))
            l1 = self._train_one(self.top_net, opt_t, Xt, T(a_t), r_t, m_t)
            l2 = self._train_one(self.side_net, opt_s, Xs, T(a_s), r_s, m_s)
            log.info("epoch %d/%d  loss top=%.4f side=%.4f", ep + 1, n_ep, l1, l2)
        self.top_net.eval()
        self.side_net.eval()
        return self

    @torch.no_grad()
    def _run(self, net, x):
        t = torch.tensor(x[None, None], dtype=torch.float32, device=self.device)
        return net(t)[0].cpu().numpy()

    def _raw_top(self, x):
        o = self._run(self.top_net, x)
        return float(1 / (1 + np.exp(-o[0]))), max(0.0, float(o[1]) * self.cfg["ml"]["regression_scale_rel"])

    def _raw_side(self, x):
        o = self._run(self.side_net, x)
        return float(1 / (1 + np.exp(-o[0]))), float(o[1]) * self.cfg["ml"]["regression_scale_deg"]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"backend": "torch", "cfg": self.cfg, "seed": self.seed, "thr": self.thr,
                    "top": self.top_net.state_dict(), "side": self.side_net.state_dict()}, path)

    @classmethod
    def load(cls, path: Path) -> "TorchCNN":
        d = torch.load(path, map_location="cpu")
        obj = cls(d["cfg"], d["seed"])
        obj.thr = d["thr"]
        obj.top_net.load_state_dict(d["top"])
        obj.side_net.load_state_dict(d["side"])
        obj.top_net.eval()
        obj.side_net.eval()
        return obj
