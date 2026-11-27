"""Train one GAN run and evaluate it.   python train.py --dataset cifar10 --loss hybrid --alpha 0.5 --seed 0

Protocols (see README):
  n1     : every loss uses the SAME setup, n_critic=1
  n5     : every loss uses the SAME setup, n_critic=5
  native : loss-specific settings of the original paper (confounded; kept for transparency)
Common to n1/n5: Adam(0.5,0.999), lr 2e-4 for G and D, LayerNorm critic, no spectral norm.
Every protocol processes the same number of real batches per epoch (one critic step per batch).
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from gan_bench.data import load_arrays
from gan_bench.losses import LOSSES, Objective
from gan_bench.metrics import (FeatureExtractor, RealReference, kid, lipschitz_probe,
                               mode_variance, precision_recall, stability_cv)
from gan_bench.models import Critic, Generator, count_params

MATCHED = dict(n_critic=1, lr_g=2e-4, lr_d=2e-4, critic_norm="ln", sn=False)
NATIVE_WASS = dict(n_critic=5, lr_g=2e-4, lr_d=4e-4, critic_norm="bn", sn=True)
NATIVE_PLAIN = dict(n_critic=1, lr_g=2e-4, lr_d=2e-4, critic_norm="bn", sn=False)
NATIVE = {"std": NATIVE_PLAIN, "lsgan": NATIVE_PLAIN,
          "hinge": dict(NATIVE_PLAIN, sn=True),
          "wgan": NATIVE_WASS, "wgangp": NATIVE_WASS, "hinge_gp": NATIVE_WASS, "hybrid": NATIVE_WASS}
DEFAULT_EPOCHS = {"cifar10": 100, "eurosat": 150, "chexpert": 50}


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["cifar10", "eurosat", "chexpert"])
    p.add_argument("--loss", required=True, choices=LOSSES)
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--alpha_end", type=float, default=None, help="linear alpha schedule alpha->alpha_end")
    p.add_argument("--protocol", default="n5", choices=["n1", "n5", "native"])
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--nz", type=int, default=100)
    p.add_argument("--gp_lambda", type=float, default=10.0)
    p.add_argument("--clip", type=float, default=0.01)
    p.add_argument("--n_critic", type=int, default=None)
    p.add_argument("--lr_g", type=float, default=None)
    p.add_argument("--lr_d", type=float, default=None)
    p.add_argument("--critic_norm", default=None, choices=["ln", "bn", "none"])
    p.add_argument("--sn", type=int, default=None)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--n_fid", type=int, default=10000, help="generated/real samples for FID/KID/PR")
    p.add_argument("--feat", default="inception", choices=["inception", "xrv"])
    p.add_argument("--data_root", default="data")
    p.add_argument("--chexpert_root", default=None)
    p.add_argument("--max_images", type=int, default=None, help="cap #train images (CheXpert)")
    p.add_argument("--out", default="results")
    p.add_argument("--overwrite", action="store_true")
    return p.parse_args()


def resolve(a):
    cfg = dict(NATIVE[a.loss] if a.protocol == "native" else MATCHED)
    if a.protocol == "n5":
        cfg["n_critic"] = 5
    for k in ("n_critic", "lr_g", "lr_d", "critic_norm", "sn"):
        v = getattr(a, k)
        if v is not None:
            cfg[k] = v
    cfg["sn"] = bool(cfg["sn"])
    return cfg


def alpha_at(a, epoch, epochs):
    if a.alpha_end is None or epochs == 1:
        return a.alpha
    return a.alpha + (a.alpha_end - a.alpha) * (epoch - 1) / (epochs - 1)


def tag_of(a):
    if a.loss != "hybrid":
        return a.loss
    return f"hybrid_a{a.alpha:g}" if a.alpha_end is None else f"hybrid_a{a.alpha:g}to{a.alpha_end:g}"


@torch.no_grad()
def generate(G, n, nz, device, seed=1234, bs=500):
    g = torch.Generator(device=device).manual_seed(seed)
    G.eval()
    outs = [G(torch.randn(min(bs, n - i), nz, device=device, generator=g)).float() for i in range(0, n, bs)]
    G.train()
    return torch.cat(outs)


def main():
    a = parse()
    cfg = resolve(a)
    epochs = a.epochs or DEFAULT_EPOCHS[a.dataset]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tag = tag_of(a)
    run_dir = Path(a.out) / a.protocol / a.dataset / tag / f"seed{a.seed}"
    if (run_dir / "result.json").exists() and not a.overwrite:
        print("exists, skipping", run_dir)
        return
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.backends.cudnn.benchmark = True

    x_np, _ = load_arrays(a.dataset, "train", a.data_root, a.chexpert_root, 64, a.max_images)
    X = torch.from_numpy(x_np).permute(0, 3, 1, 2).contiguous().to(dev)  # uint8 NCHW on device
    N = X.size(0)

    # fixed real reference set for FID/KID/PR (same for every run of this dataset)
    ref_path = Path(a.data_root) / "cache" / f"ref_{a.dataset}_{a.feat}_{a.n_fid}.npz"
    ext = FeatureExtractor(a.feat, dev)
    if ref_path.exists():
        f_real = np.load(ref_path)["f"]
    else:
        idx = np.random.RandomState(0).choice(N, min(a.n_fid, N), replace=False)
        real_ref = X[torch.from_numpy(idx).to(dev)].float() / 127.5 - 1
        f_real = ext(real_ref)
        np.savez(ref_path, f=f_real)
    ref = RealReference(f_real)
    mv_real = mode_variance(f_real)

    G = Generator(a.nz).to(dev)
    D = Critic(norm=cfg["critic_norm"], sn=cfg["sn"]).to(dev)
    optG = torch.optim.Adam(G.parameters(), cfg["lr_g"], betas=(0.5, 0.999))
    optD = torch.optim.Adam(D.parameters(), cfg["lr_d"], betas=(0.5, 0.999))
    obj = Objective(a.loss, a.gp_lambda, a.clip)

    def batch(idx):
        r = X[idx].float() / 127.5 - 1
        flip = torch.rand(r.size(0), device=dev) < 0.5
        return torch.where(flip[:, None, None, None], r.flip(3), r)

    hist, epoch_times, peak_mem = [], [], None
    step = 0
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, epochs + 1):
        alpha = alpha_at(a, epoch, epochs)
        if dev == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        perm = torch.randperm(N, device=dev)
        dl, gl, gn, gpn = [], [], [], []
        for i in range(0, N - a.batch + 1, a.batch):
            real = batch(perm[i:i + a.batch])
            with torch.no_grad():
                fake = G(torch.randn(a.batch, a.nz, device=dev))
            d_loss, st = obj.d_loss(D, real, fake, alpha)
            optD.zero_grad(set_to_none=True)
            d_loss.backward()
            optD.step()
            if obj.clips_weights:
                for p in D.parameters():
                    p.data.clamp_(-a.clip, a.clip)
            step += 1
            dl.append(d_loss.item())
            if "gp_norm" in st:
                gpn.append(st["gp_norm"])
            if step % cfg["n_critic"] == 0:
                fake = G(torch.randn(a.batch, a.nz, device=dev))
                g_loss = obj.g_loss(D, fake)
                optG.zero_grad(set_to_none=True)
                g_loss.backward()
                gn.append(torch.nn.utils.clip_grad_norm_(G.parameters(), float("inf")).item())
                optG.step()
                gl.append(g_loss.item())
        if dev == "cuda":
            torch.cuda.synchronize()
            if peak_mem is None:
                peak_mem = torch.cuda.max_memory_allocated() / 1e9
        epoch_times.append(time.perf_counter() - t0)
        rec = dict(epoch=epoch, alpha=alpha, d_loss=float(np.mean(dl)),
                   g_loss=float(np.mean(gl)) if gl else None,
                   g_grad_norm=float(np.mean(gn)) if gn else None,
                   gp_norm=float(np.mean(gpn)) if gpn else None)
        if epoch % a.eval_every == 0 or epoch == epochs:
            f_fake = ext(generate(G, a.n_fid, a.nz, dev))
            rec["fid"] = ref.fid(f_fake)
            rec["mode_var"] = mode_variance(f_fake)
            print(f"[{a.dataset}/{tag}/s{a.seed}] ep {epoch} FID {rec['fid']:.2f} "
                  f"MV {rec['mode_var']:.3f} t/ep {epoch_times[-1]:.1f}s", flush=True)
        hist.append(rec)

    # ---- final evaluation (final checkpoint is the reported number) ----
    imgs = generate(G, a.n_fid, a.nz, dev)
    f_fake = ext(imgs)
    fid_final = ref.fid(f_fake)
    kid_m, kid_s = kid(f_real, f_fake)
    prec, rec_ = precision_recall(f_real, f_fake, device=dev)
    fids = [h["fid"] for h in hist if "fid" in h]
    idx_lip = torch.randperm(N, device=dev)[:a.batch]
    lip = lipschitz_probe(D, batch(idx_lip), G(torch.randn(a.batch, a.nz, device=dev)).detach())
    final = dict(fid=fid_final, kid=kid_m, kid_std=kid_s, precision=prec, recall=rec_,
                 mode_var=mode_variance(f_fake), mode_var_real=mv_real,
                 stability_cv=stability_cv(fids, 5), best_fid_diagnostic=float(min(fids)),
                 critic_grad_norm_probe=lip,
                 g_grad_norm_mean_last10=float(np.mean([h["g_grad_norm"] for h in hist[-10:]
                                                        if h["g_grad_norm"] is not None] or [np.nan])))
    result = dict(dataset=a.dataset, loss=a.loss, tag=tag, alpha=a.alpha, alpha_end=a.alpha_end,
                  protocol=a.protocol, seed=a.seed, epochs=epochs, config=cfg, args=vars(a),
                  final=final, history=hist,
                  cost=dict(sec_per_epoch=float(np.mean(epoch_times)), train_time_s=float(np.sum(epoch_times)),
                            peak_mem_gb=peak_mem, params_G=count_params(G), params_D=count_params(D),
                            images_per_s=float((N // a.batch) * a.batch / np.mean(epoch_times))))
    json.dump(result, open(run_dir / "result.json", "w"), indent=1)
    torch.save(G.state_dict(), run_dir / "G_final.pt")
    from torchvision.utils import save_image
    save_image(imgs[:64], run_dir / "samples.png", nrow=8, normalize=True, value_range=(-1, 1))
    print("done", run_dir, f"FID(final)={fid_final:.2f}")


if __name__ == "__main__":
    main()
