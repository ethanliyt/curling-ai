"""M5: train the value network for one shot index from engine.selfplay data.

  python tools/m5_train.py --stage 15 --data "data/m5/s15_*.npz" --out models/v15.npz

Mirror augmentation (x -> -x is strategically equivalent: the ice is symmetric and the handle
can be chosen either way). Reports cross-entropy, the error in expected end score, and the
error in win probability (what the search actually uses). Exports weights for the numpy
forward pass in engine/valuenet.py and checks that both give the same answer.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine.valuenet import N_GLOBAL_F, N_OUT, N_STONE_F, N_U, ValueNet, global_features, stone_features  # noqa: E402

K = np.arange(-8, 9, dtype=np.float32)


class Net(nn.Module):
    def __init__(self, hs: int = 64, hr: int = 128):
        super().__init__()
        self.phi1 = nn.Linear(N_STONE_F, hs)
        self.phi2 = nn.Linear(hs, hs)
        self.rho1 = nn.Linear(2 * hs + N_GLOBAL_F + N_U, hr)
        self.rho2 = nn.Linear(hr, hr)
        self.out = nn.Linear(hr, N_OUT)

    def forward(self, sf, mask, gf, u):
        h = torch.relu(self.phi2(torch.relu(self.phi1(sf)))) * mask.unsqueeze(-1)
        s = h.sum(1)
        cnt = mask.sum(1, keepdim=True).clamp(min=1.0)
        z = torch.cat([s / 8.0, s / cnt, gf, u], 1)
        z = torch.relu(self.rho2(torch.relu(self.rho1(z))))
        return self.out(z)


def load(pattern: str):
    files = sorted(glob.glob(pattern))
    if not files:
        raise SystemExit(f"no data matches {pattern}")
    parts = [np.load(f) for f in files]
    cat = lambda k: np.concatenate([p[k] for p in parts])   # noqa: E731
    pos, alive, hammer, shot = cat("pos"), cat("alive"), cat("hammer"), cat("shot")
    skills, ice, u, target = cat("skills"), cat("ice"), cat("u"), cat("target")
    mirror = pos.copy()
    mirror[..., 0] *= -1.0
    pos2 = np.concatenate([pos, mirror])
    rep = lambda a: np.concatenate([a, a])   # noqa: E731
    alive2, hammer2, shot2, skills2, ice2, u2, t2 = map(rep, (alive, hammer, shot, skills, ice, u, target))
    sf = stone_features(pos2, alive2, hammer2.astype(int))
    gf = global_features(shot2.astype(np.float32), skills2.astype(np.float32), ice2.astype(np.float32))
    return (torch.tensor(sf), torch.tensor(alive2.astype(np.float32)), torch.tensor(gf),
            torch.tensor(u2), torch.tensor(t2), len(files), len(pos))


def export(net: Net, path: Path):
    d = {}
    for name in ("phi1", "phi2", "rho1", "rho2", "out"):
        lin = getattr(net, name)
        d[f"{name}.w"] = lin.weight.detach().cpu().numpy().T.astype(np.float32)
        d[f"{name}.b"] = lin.bias.detach().cpu().numpy().astype(np.float32)
    np.savez(path, **d)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    torch.manual_seed(a.seed)
    t0 = time.time()
    sf, mask, gf, u, tgt, nfiles, nraw = load(a.data)
    n = len(tgt)
    perm = torch.randperm(n)
    nval = max(1, n // 10)
    val, tr = perm[:nval], perm[nval:]
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
    best, best_state, bad = 1e9, None, 0
    kk = torch.tensor(K)

    def run(idx, train: bool):
        net.train(train)
        tot, cnt = 0.0, 0
        for i in range(0, len(idx), 1024):
            b = idx[i:i + 1024]
            logits = net(sf[b], mask[b], gf[b], u[b])
            loss = -(tgt[b] * torch.log_softmax(logits, 1)).sum(1).mean()
            if train:
                opt.zero_grad()
                loss.backward()
                opt.step()
            tot += loss.item() * len(b)
            cnt += len(b)
        return tot / cnt

    for ep in range(a.epochs):
        tr = tr[torch.randperm(len(tr))]
        run(tr, True)
        with torch.no_grad():
            vl = run(val, False)
        sched.step(vl)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 8:
                break
    net.load_state_dict(best_state)
    with torch.no_grad():
        p = torch.softmax(net(sf[val], mask[val], gf[val], u[val]), 1)
        e_pred, e_true = (p * kk).sum(1), (tgt[val] * kk).sum(1)
        wp_pred, wp_true = (p * u[val]).sum(1), (tgt[val] * u[val]).sum(1)
        ent = -(tgt[val] * torch.log(tgt[val].clamp(min=1e-9))).sum(1).mean()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    export(net, out)
    # numpy forward must match torch
    vn = ValueNet(out)
    chk = vn.predict(sf[val[:256]].numpy(), mask[val[:256]].numpy(), gf[val[:256]].numpy(), u[val[:256]].numpy())
    assert np.allclose(chk, p[:256].numpy(), atol=1e-4), "numpy/torch mismatch"
    report = {
        "stage": a.stage, "files": nfiles, "samples": nraw, "epochs": ep + 1, "val_ce": round(best, 4),
        "target_entropy": round(float(ent), 4),
        "score_mae": round(float((e_pred - e_true).abs().mean()), 4),
        "wp_mae": round(float((wp_pred - wp_true).abs().mean()), 4),
        "seconds": round(time.time() - t0, 1),
    }
    print(json.dumps(report), flush=True)
    with open(out.with_suffix(".json"), "w") as f:
        json.dump(report, f, indent=1)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
