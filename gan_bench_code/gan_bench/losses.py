"""All adversarial objectives. The critic returns raw scores (logits)."""
import torch
import torch.nn.functional as F

LOSSES = ["std", "lsgan", "wgan", "wgangp", "hinge", "hinge_gp", "hybrid"]


def gradient_penalty(D, real, fake):
    b = real.size(0)
    eps = torch.rand(b, 1, 1, 1, device=real.device)
    xh = (eps * real + (1 - eps) * fake.detach()).requires_grad_(True)
    out = D(xh)
    g = torch.autograd.grad(out.sum(), xh, create_graph=True)[0]
    gn = g.flatten(1).norm(2, dim=1)
    return ((gn - 1) ** 2).mean(), gn.mean().detach()


class Objective:
    def __init__(self, name, gp_lambda=10.0, clip=0.01):
        assert name in LOSSES, name
        self.name, self.gp_lambda, self.clip = name, gp_lambda, clip

    @property
    def clips_weights(self):
        return self.name == "wgan"

    def d_loss(self, D, real, fake, alpha=0.5):
        n, lam = self.name, self.gp_lambda
        dr, df = D(real), D(fake.detach())
        stats = {"w_est": (dr.mean() - df.mean()).item()}
        if n == "std":
            loss = F.softplus(-dr).mean() + F.softplus(df).mean()
        elif n == "lsgan":
            loss = 0.5 * ((dr - 1) ** 2).mean() + 0.5 * (df ** 2).mean()
        elif n == "wgan":
            loss = df.mean() - dr.mean()
        elif n == "hinge":
            loss = F.relu(1 - dr).mean() + F.relu(1 + df).mean()
        else:
            hinge = F.relu(1 - dr).mean() + F.relu(1 + df).mean()
            wass = df.mean() - dr.mean()
            gp, gn = gradient_penalty(D, real, fake)
            stats["gp_norm"] = gn.item()
            if n == "wgangp":
                loss = wass + lam * gp
            elif n == "hinge_gp":
                loss = hinge + lam * gp
            else:  # hybrid: alpha * L_WGAN-GP + (1 - alpha) * L_Hinge
                loss = alpha * (wass + lam * gp) + (1 - alpha) * hinge
        return loss, stats

    def g_loss(self, D, fake):
        df = D(fake)
        if self.name == "std":      # non-saturating
            return F.softplus(-df).mean()
        if self.name == "lsgan":
            return 0.5 * ((df - 1) ** 2).mean()
        return -df.mean()           # wgan, wgangp, hinge, hinge_gp, hybrid (shared objective)
