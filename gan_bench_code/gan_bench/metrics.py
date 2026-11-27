"""FID, KID, precision/recall, normalised mode variance, stability, Lipschitz probe."""
import numpy as np
import torch


class FeatureExtractor:
    """kind='inception': pytorch-fid Inception-v3 pool3 (2048-d).
       kind='xrv'      : TorchXRayVision DenseNet121 (CheXpert-trained) features (optional)."""

    def __init__(self, kind="inception", device="cuda"):
        self.kind, self.device = kind, device
        if kind == "inception":
            from pytorch_fid.inception import InceptionV3
            self.net = InceptionV3([InceptionV3.BLOCK_INDEX_BY_DIM[2048]]).to(device).eval()
        elif kind == "xrv":
            import torchxrayvision as xrv
            self.net = xrv.models.DenseNet(weights="densenet121-res224-chex").to(device).eval()
        else:
            raise ValueError(kind)

    @torch.no_grad()
    def __call__(self, x, bs=250):
        """x: float tensor in [-1,1], shape (N,3,H,W). Returns float64 numpy (N,D)."""
        outs = []
        for i in range(0, len(x), bs):
            b = x[i:i + bs].to(self.device).float()
            if self.kind == "inception":
                f = self.net((b + 1) / 2)[0].squeeze(-1).squeeze(-1)
            else:
                g = torch.nn.functional.interpolate(b.mean(1, keepdim=True), size=224,
                                                    mode="bilinear", align_corners=False)
                f = self.net.features2(g * 1024.0)
            outs.append(f.double().cpu())
        return torch.cat(outs).numpy()


def _stats(f):
    return f.mean(0), np.cov(f, rowvar=False)


class RealReference:
    def __init__(self, f_real):
        self.f = f_real
        self.mu, self.sigma = _stats(f_real)

    def fid(self, f_fake):
        from pytorch_fid.fid_score import calculate_frechet_distance
        mu, sigma = _stats(f_fake)
        return float(calculate_frechet_distance(self.mu, self.sigma, mu, sigma))


def kid(f_real, f_fake, n_sub=50, sub=1000, seed=0):
    """Unbiased MMD^2 with cubic polynomial kernel (Binkowski et al.)."""
    rng = np.random.RandomState(seed)
    d = f_real.shape[1]
    m = min(sub, len(f_real), len(f_fake))
    vals = []
    for _ in range(n_sub):
        x = f_real[rng.choice(len(f_real), m, replace=False)]
        y = f_fake[rng.choice(len(f_fake), m, replace=False)]
        a, b, c = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        vals.append((a.sum() - np.trace(a)) / (m * (m - 1))
                    + (b.sum() - np.trace(b)) / (m * (m - 1)) - 2 * c.mean())
    return float(np.mean(vals)), float(np.std(vals))


@torch.no_grad()
def precision_recall(f_real, f_fake, k=3, n=5000, device="cuda", seed=0):
    """k-NN manifold precision/recall (Kynkaanniemi et al., 2019)."""
    rng = np.random.RandomState(seed)
    R = f_real[rng.choice(len(f_real), min(n, len(f_real)), replace=False)]
    G = f_fake[rng.choice(len(f_fake), min(n, len(f_fake)), replace=False)]
    R = torch.tensor(R, dtype=torch.float32, device=device)
    G = torch.tensor(G, dtype=torch.float32, device=device)

    def radii(X):
        return torch.cdist(X, X).kthvalue(k + 1, dim=1).values  # skip self (distance 0)

    rr, rg = radii(R), radii(G)
    d_gr = torch.cdist(G, R)                                   # (n_fake, n_real)
    precision = (d_gr <= rr[None, :]).any(1).float().mean().item()
    recall = (d_gr.T <= rg[None, :]).any(1).float().mean().item()
    return precision, recall


def mode_variance(f):
    """Mean squared distance to the centroid of L2-normalised features (range [0, 2])."""
    f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-12)
    return float(((f - f.mean(0)) ** 2).sum(1).mean())


def stability_cv(fids, last_n=5):
    x = np.asarray(fids[-last_n:], dtype=float)
    if len(x) < 2:
        return float("nan")
    return float(x.std(ddof=1) / x.mean())


def lipschitz_probe(D, real, fake):
    """Mean ||grad_x D|| at random interpolates (should be ~1 under a gradient penalty)."""
    with torch.enable_grad():
        eps = torch.rand(real.size(0), 1, 1, 1, device=real.device)
        xh = (eps * real + (1 - eps) * fake.detach()).requires_grad_(True)
        g = torch.autograd.grad(D(xh).sum(), xh)[0]
    return g.flatten(1).norm(2, dim=1).mean().item()
