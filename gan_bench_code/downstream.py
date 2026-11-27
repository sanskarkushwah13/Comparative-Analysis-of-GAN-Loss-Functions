"""Downstream utility test (answers 'does synthetic data help?').

An unconditional GAN has no labels, so synthetic images are pseudo-labelled by a teacher that is
trained only on a small labelled real subset. We compare, on the REAL held-out test split:
  baseline : classifier trained on the labelled real subset only
  +synth   : labelled real + pseudo-labelled GAN images
  +real_u  : labelled real + pseudo-labelled UNLABELLED REAL images (control / upper reference)
python downstream.py --run_dir results/n5/cifar10/hybrid_a0.5/seed0 --label_frac 0.1
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from gan_bench.data import load_arrays
from gan_bench.models import Generator


def small_cnn(nc):
    def blk(i, o):
        return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(True), nn.MaxPool2d(2))
    return nn.Sequential(blk(3, 64), blk(64, 128), blk(128, 256), blk(256, 256),
                         nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(256, nc))


def train_clf(x, y, nc, epochs, dev, seed):
    torch.manual_seed(seed)
    m = small_cnn(nc).to(dev)
    opt = torch.optim.Adam(m.parameters(), 1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = x.size(0)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(n, device=dev)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            xb = x[idx].float() / 127.5 - 1
            flip = torch.rand(xb.size(0), device=dev) < 0.5
            xb = torch.where(flip[:, None, None, None], xb.flip(3), xb)
            loss = F.cross_entropy(m(xb), y[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()
    return m


@torch.no_grad()
def predict(m, x, dev, bs=512):
    m.eval()
    return torch.cat([F.softmax(m(x[i:i + bs].float().to(dev) / 127.5 - 1), 1) for i in range(0, len(x), bs)])


def scores(prob, y):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    pred, yn = prob.argmax(1).cpu().numpy(), y.cpu().numpy()
    out = dict(acc=float((pred == yn).mean()), bal_acc=float(balanced_accuracy_score(yn, pred)))
    if prob.size(1) == 2:
        out["auroc"] = float(roc_auc_score(yn, prob[:, 1].cpu().numpy()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", required=True)
    p.add_argument("--label_frac", type=float, default=0.1)
    p.add_argument("--n_syn", type=int, default=20000)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--data_root", default="data")
    p.add_argument("--chexpert_root", default=None)
    p.add_argument("--label_col", default="Cardiomegaly")
    a = p.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = Path(a.run_dir)
    res = json.load(open(run / "result.json"))
    ds = res["dataset"]
    xtr, ytr = load_arrays(ds, "train", a.data_root, a.chexpert_root, 64, res["args"].get("max_images"), a.label_col)
    xte, yte = load_arrays(ds, "test", a.data_root, a.chexpert_root, 64, None, a.label_col)
    keep_tr, keep_te = ytr >= 0, yte >= 0          # drops uncertain/missing CheXpert labels
    xtr, ytr, xte, yte = xtr[keep_tr], ytr[keep_tr], xte[keep_te], yte[keep_te]
    nc = int(ytr.max()) + 1
    rng = np.random.RandomState(a.seed)
    lab = np.concatenate([rng.permutation(np.where(ytr == c)[0])[:max(1, int(a.label_frac * (ytr == c).sum()))]
                          for c in range(nc)])
    unl = np.setdiff1d(np.arange(len(ytr)), lab)
    T = lambda arr: torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(dev)
    xl, yl = T(xtr[lab]), torch.from_numpy(ytr[lab]).to(dev)
    xt, yt = T(xte), torch.from_numpy(yte).to(dev)

    teacher = train_clf(xl, yl, nc, a.epochs, dev, a.seed)
    out = dict(n_labelled=len(lab), label_frac=a.label_frac, n_syn=a.n_syn, baseline=scores(predict(teacher, xt, dev), yt))

    G = Generator(res["args"]["nz"]).to(dev)
    G.load_state_dict(torch.load(run / "G_final.pt", map_location=dev))
    G.eval()
    with torch.no_grad():
        g = torch.Generator(device=dev).manual_seed(777)
        syn = torch.cat([G(torch.randn(min(500, a.n_syn - i), res["args"]["nz"], device=dev, generator=g))
                         for i in range(0, a.n_syn, 500)])
    syn = ((syn + 1) * 127.5).round().clamp(0, 255).to(torch.uint8)
    ys = predict(teacher, syn, dev).argmax(1)
    s_model = train_clf(torch.cat([xl, syn]), torch.cat([yl, ys]), nc, a.epochs, dev, a.seed)
    out["with_synth"] = scores(predict(s_model, xt, dev), yt)

    ru = T(xtr[rng.permutation(unl)[:a.n_syn]])
    yr = predict(teacher, ru, dev).argmax(1)
    r_model = train_clf(torch.cat([xl, ru]), torch.cat([yl, yr]), nc, a.epochs, dev, a.seed)
    out["with_real_unlabelled"] = scores(predict(r_model, xt, dev), yt)
    json.dump(out, open(run / "downstream.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
