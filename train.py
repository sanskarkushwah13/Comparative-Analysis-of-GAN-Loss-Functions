"""
train.py  —  Unified GAN Benchmark (Reviewer-Corrected)
=========================================================
Datasets  : CIFAR-10 | EuroSAT | CheXpert | CelebA
Losses    : standard | lsgan | wgan | wgangp | hinge | hybrid
Hybrid    : L_alpha = alpha * L_WGAN-GP + (1-alpha) * L_Hinge   [PAPER FORMULA]

Reviewer fixes applied
----------------------
[FIX-1]  Unified hybrid formula across ALL datasets
[FIX-2]  Same hyperparams for ALL losses: lr=2e-4, beta=(0.5,0.999), n_critic=1
[FIX-3]  FID pool = 10,000 samples
[FIX-4]  Mean +/- std over seeds (run with --seed 0/1/2 separately, aggregate later)
[FIX-5]  FID at FINAL epoch (not best checkpoint)
[FIX-6]  Precision & Recall added
[FIX-7]  Alpha sensitivity: pass --alpha 0.3 / 0.5 / 0.9
[FIX-8]  Runtime logging per epoch
[FIX-9]  InstanceNorm in D for WGAN-GP / hybrid (no BN + GP conflict)
[FIX-10] WGAN clip on backbone only
"""

import os, csv, time, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torchvision
import torchvision.transforms as T
import torchvision.models as tvm
from torchvision.utils import save_image, make_grid
from torch.utils.data import DataLoader, Dataset
from scipy import linalg
from PIL import Image
import glob

# ─────────────────────────────────────────────────────────────────────────────
# ARGS
# ─────────────────────────────────────────────────────────────────────────────
parser = argparse.ArgumentParser()
parser.add_argument("--dataset",    type=str,   required=True,
                    choices=["cifar10","eurosat","chexpert","celeba"])
parser.add_argument("--loss",       type=str,   required=True,
                    choices=["standard","lsgan","wgan","wgangp","hinge","hybrid"])
parser.add_argument("--alpha",      type=float, default=0.5,
                    help="Hybrid weight: alpha*WGAN-GP + (1-alpha)*Hinge")
parser.add_argument("--seed",       type=int,   default=0)
parser.add_argument("--epochs",     type=int,   default=100)
parser.add_argument("--batch_size", type=int,   default=64)
parser.add_argument("--nz",         type=int,   default=100)
parser.add_argument("--ngf",        type=int,   default=64)
parser.add_argument("--ndf",        type=int,   default=64)
# [FIX-2] UNIFIED lr for ALL losses
parser.add_argument("--lr",         type=float, default=2e-4)
parser.add_argument("--beta1",      type=float, default=0.5)
parser.add_argument("--beta2",      type=float, default=0.999)
# [FIX-2] n_critic=1 for ALL losses
parser.add_argument("--n_critic",   type=int,   default=1)
parser.add_argument("--lambda_gp",  type=float, default=10.0)
# [FIX-3] FID pool 10000
parser.add_argument("--fid_pool",   type=int,   default=10000)
parser.add_argument("--fid_every",  type=int,   default=10)
parser.add_argument("--data_root",  type=str,   default="~/dataset")
parser.add_argument("--out_root",   type=str,   default="./results")
parser.add_argument("--num_workers",type=int,   default=4)
parser.add_argument("--img_size",   type=int,   default=64)
args = parser.parse_args()

# ── Seed ──────────────────────────────────────────────────────────────────────
torch.manual_seed(args.seed)
np.random.seed(args.seed)
torch.backends.cudnn.deterministic = True

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Device: {device}")

# ── Output dir ────────────────────────────────────────────────────────────────
# Format: results/cifar10/hybrid_alpha0.5/seed0/
alpha_tag = f"_alpha{args.alpha}" if args.loss == "hybrid" else ""
run_tag   = f"{args.loss}{alpha_tag}"
out_dir   = os.path.join(args.out_root, args.dataset, run_tag, f"seed{args.seed}")
os.makedirs(os.path.join(out_dir, "samples"),     exist_ok=True)
os.makedirs(os.path.join(out_dir, "checkpoints"), exist_ok=True)
print(f"Output: {out_dir}")


# ─────────────────────────────────────────────────────────────────────────────
# DATASETS
# ─────────────────────────────────────────────────────────────────────────────

PATHOLOGY_COLS = [
    "No Finding","Enlarged Cardiomediastinum","Cardiomegaly","Lung Opacity",
    "Lung Lesion","Edema","Consolidation","Pneumonia","Atelectasis",
    "Pneumothorax","Pleural Effusion","Pleural Other","Fracture","Support Devices"
]

class CheXpertDataset(Dataset):
    def __init__(self, csv_path, data_root, transform=None):
        import pandas as pd
        df = pd.read_csv(csv_path)
        def _abs(p):
            parts = p.replace("\\","/").split("/")
            if parts[0].lower().startswith("chexpert"):
                parts = parts[1:]
            return os.path.join(data_root, *parts)
        df["Path"] = df["Path"].apply(_abs)
        df = df[df["Frontal/Lateral"]=="Frontal"].reset_index(drop=True)
        for col in PATHOLOGY_COLS:
            if col not in df.columns:
                df[col] = 0.0
        df[PATHOLOGY_COLS] = df[PATHOLOGY_COLS].replace(-1, float("nan"))
        self.df = df
        self.transform = transform

    def __len__(self): return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["Path"]).convert("RGB")
        if self.transform: img = self.transform(img)
        labels = torch.tensor(
            row[PATHOLOGY_COLS].values.astype(np.float32), dtype=torch.float32)
        return img, labels


class EuroSATDataset(Dataset):
    def __init__(self, root, transform=None):
        self.transform = transform
        self.samples   = []
        class_dirs = sorted([d for d in os.listdir(root)
                              if os.path.isdir(os.path.join(root,d))])
        for cls in class_dirs:
            cls_dir = os.path.join(root, cls)
            files = (glob.glob(os.path.join(cls_dir,"*.jpg")) +
                     glob.glob(os.path.join(cls_dir,"*.png")) +
                     glob.glob(os.path.join(cls_dir,"*.tif")))
            self.samples.extend(files)
        print(f"  EuroSAT: {len(self.samples)} images from {len(class_dirs)} classes")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img = Image.open(self.samples[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, 0


class CelebADataset(Dataset):
    """Loads CelebA train split directly from img_align_celeba (Kaggle or torchvision layout)."""
    def __init__(self, data_root, transform=None, max_train=162770):
        self.transform = transform
        candidates = [
            os.path.join(data_root, "celeba_raw", "img_align_celeba"),
            os.path.join(data_root, "celeba", "img_align_celeba"),
            os.path.join(data_root, "celeba"),
        ]
        files = []
        chosen = None
        for d in candidates:
            if not os.path.isdir(d):
                continue
            f1 = sorted(glob.glob(os.path.join(d, "*.jpg")) + glob.glob(os.path.join(d, "*.png")))
            if not f1:
                f1 = sorted(glob.glob(os.path.join(d, "*", "*.jpg")) + glob.glob(os.path.join(d, "*", "*.png")))
            if f1:
                files = f1
                chosen = d
                break
        if not files:
            raise FileNotFoundError(f"No CelebA images found in: {candidates}")
        if len(files) >= max_train:
            files = files[:max_train]
        self.samples = files
        print(f"  CelebA train: {len(self.samples)} images from {chosen}")

    def __len__(self): return len(self.samples)

    def __getitem__(self, idx):
        img = Image.open(self.samples[idx]).convert("RGB")
        if self.transform: img = self.transform(img)
        return img, 0


def get_dataloader():
    data_root = os.path.expanduser(args.data_root)
    sz = args.img_size
    norm = T.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))

    if args.dataset == "cifar10":
        tfm = T.Compose([T.Resize((sz,sz)), T.ToTensor(), norm])
        ds  = torchvision.datasets.CIFAR10(
            root=os.path.join(data_root,"cifar10"),
            train=True, download=True, transform=tfm)

    elif args.dataset == "eurosat":
        tfm = T.Compose([T.Resize((sz,sz)),
                         T.RandomHorizontalFlip(),
                         T.RandomVerticalFlip(),
                         T.ToTensor(), norm])
        ds  = EuroSATDataset(root=os.path.join(data_root,"eurosat","EuroSAT_RGB"),
                             transform=tfm)

    elif args.dataset == "chexpert":
        tfm = T.Compose([T.Resize((sz,sz)), T.ToTensor(), norm])
        csv_path = os.path.join(data_root,"CheXpert-v1.0-small","train.csv")
        ds  = CheXpertDataset(csv_path=csv_path,
                              data_root=os.path.join(data_root,"CheXpert-v1.0-small"),
                              transform=tfm)

    elif args.dataset == "celeba":
        tfm = T.Compose([T.CenterCrop(178), T.Resize((sz,sz)), T.ToTensor(), norm])
        ds  = CelebADataset(data_root=data_root, transform=tfm)

    return DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                      num_workers=args.num_workers, pin_memory=True, drop_last=True,
                      persistent_workers=(args.num_workers > 0))


# ─────────────────────────────────────────────────────────────────────────────
# ARCHITECTURE  (DCGAN backbone — identical across ALL datasets/losses)
# ─────────────────────────────────────────────────────────────────────────────

def weights_init(m):
    classname = m.__class__.__name__
    if "Conv" in classname:
        nn.init.normal_(m.weight.data, 0.0, 0.02)
    elif "BatchNorm" in classname or "InstanceNorm" in classname:
        if hasattr(m, "weight") and m.weight is not None:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
        if hasattr(m, "bias") and m.bias is not None:
            nn.init.constant_(m.bias.data, 0)


class Generator(nn.Module):
    """z(nz,1,1) → 3×img_size  — 3 or 4 upsampling blocks"""
    def __init__(self, nz, ngf, nc=3, img_size=64):
        super().__init__()
        # 32×32 needs 3 blocks; 64×64 needs 4 blocks
        if img_size == 32:
            self.net = nn.Sequential(
                nn.ConvTranspose2d(nz,   ngf*8, 4,1,0, bias=False),
                nn.BatchNorm2d(ngf*8), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*8,ngf*4, 4,2,1, bias=False),
                nn.BatchNorm2d(ngf*4), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*4,ngf*2, 4,2,1, bias=False),
                nn.BatchNorm2d(ngf*2), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*2,nc,    4,2,1, bias=False),
                nn.Tanh(),
            )
        else:  # 64×64
            self.net = nn.Sequential(
                nn.ConvTranspose2d(nz,   ngf*8, 4,1,0, bias=False),
                nn.BatchNorm2d(ngf*8), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*8,ngf*4, 4,2,1, bias=False),
                nn.BatchNorm2d(ngf*4), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*4,ngf*2, 4,2,1, bias=False),
                nn.BatchNorm2d(ngf*2), nn.ReLU(True),
                nn.ConvTranspose2d(ngf*2,ngf,   4,2,1, bias=False),
                nn.BatchNorm2d(ngf),   nn.ReLU(True),
                nn.ConvTranspose2d(ngf, nc,     4,2,1, bias=False),
                nn.Tanh(),
            )
        self.apply(weights_init)

    def forward(self, z): return self.net(z)


class Discriminator(nn.Module):
    """
    [FIX-9] Uses InstanceNorm (not BatchNorm) so it is compatible with
    gradient penalty without introducing bias. Applies to ALL loss types
    for a fair comparison.
    """
    def __init__(self, ndf, nc=3, img_size=64):
        super().__init__()
        IN = lambda c: nn.InstanceNorm2d(c, affine=True)
        if img_size == 32:
            self.backbone = nn.Sequential(
                nn.Conv2d(nc,    ndf,   4,2,1, bias=False), nn.LeakyReLU(0.2,True),
                nn.Conv2d(ndf,   ndf*2, 4,2,1, bias=False), IN(ndf*2), nn.LeakyReLU(0.2,True),
                nn.Conv2d(ndf*2, ndf*4, 4,2,1, bias=False), IN(ndf*4), nn.LeakyReLU(0.2,True),
            )
            self.adv_head = nn.Conv2d(ndf*4, 1, 4,1,0, bias=False)
        else:  # 64×64
            self.backbone = nn.Sequential(
                nn.Conv2d(nc,    ndf,   4,2,1, bias=False), nn.LeakyReLU(0.2,True),
                nn.Conv2d(ndf,   ndf*2, 4,2,1, bias=False), IN(ndf*2), nn.LeakyReLU(0.2,True),
                nn.Conv2d(ndf*2, ndf*4, 4,2,1, bias=False), IN(ndf*4), nn.LeakyReLU(0.2,True),
                nn.Conv2d(ndf*4, ndf*8, 4,2,1, bias=False), IN(ndf*8), nn.LeakyReLU(0.2,True),
            )
            self.adv_head = nn.Conv2d(ndf*8, 1, 4,1,0, bias=False)
        self.apply(weights_init)

    def forward(self, x):
        return self.adv_head(self.backbone(x)).view(-1)

    def backbone_params(self):
        return self.backbone.parameters()


# ─────────────────────────────────────────────────────────────────────────────
# LOSS FUNCTIONS  — [FIX-1] Unified hybrid = alpha*WGAN-GP + (1-alpha)*Hinge
# ─────────────────────────────────────────────────────────────────────────────

bce = nn.BCEWithLogitsLoss()
mse = nn.MSELoss()


def gradient_penalty(D, real, fake):
    b = real.size(0)
    eps = torch.rand(b,1,1,1, device=device).expand_as(real)
    interp = (eps*real + (1-eps)*fake.detach()).requires_grad_(True)
    d_out = D(interp)
    grads = torch.autograd.grad(
        d_out, interp,
        grad_outputs=torch.ones_like(d_out),
        create_graph=True, retain_graph=True)[0]
    return ((grads.view(b,-1).norm(2,dim=1)-1)**2).mean()


def d_loss_fn(D, real, fake):
    r, f = D(real), D(fake.detach())
    loss_type = args.loss

    if loss_type == "standard":
        return 0.5*(bce(r, torch.ones_like(r)) + bce(f, torch.zeros_like(f)))

    elif loss_type == "lsgan":
        return 0.5*(mse(r, torch.ones_like(r)) + mse(f, torch.zeros_like(f)))

    elif loss_type == "wgan":
        return -(r.mean() - f.mean())

    elif loss_type == "wgangp":
        d_adv = -(r.mean() - f.mean())
        return d_adv + args.lambda_gp * gradient_penalty(D, real, fake)

    elif loss_type == "hinge":
        return F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean()

    elif loss_type == "hybrid":
        # [FIX-1] PAPER FORMULA: alpha*WGAN-GP + (1-alpha)*Hinge
        alpha = args.alpha
        # WGAN-GP part
        d_wgan = -(r.mean() - f.mean()) + args.lambda_gp * gradient_penalty(D, real, fake)
        # Hinge part
        d_hinge = F.relu(1.0 - r).mean() + F.relu(1.0 + f).mean()
        return alpha * d_wgan + (1 - alpha) * d_hinge


def g_loss_fn(D, fake):
    score = D(fake)
    loss_type = args.loss

    if loss_type == "standard":
        return bce(score, torch.ones_like(score))
    elif loss_type == "lsgan":
        return 0.5 * mse(score, torch.ones_like(score))
    elif loss_type in ("wgan", "wgangp"):
        return -score.mean()
    elif loss_type == "hinge":
        return -score.mean()
    elif loss_type == "hybrid":
        # [FIX-1] Both WGAN-GP and Hinge share same G objective: -D(fake)
        return -score.mean()


# ─────────────────────────────────────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────────────────────────────────────

class InceptionModel(nn.Module):
    def __init__(self):
        super().__init__()
        from torchvision.models import Inception_V3_Weights
        inc = tvm.inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1)
        inc.aux_logits = False
        self.feat_layers = nn.Sequential(
            inc.Conv2d_1a_3x3, inc.Conv2d_2a_3x3, inc.Conv2d_2b_3x3,
            nn.MaxPool2d(3,2), inc.Conv2d_3b_1x1, inc.Conv2d_4a_3x3,
            nn.MaxPool2d(3,2), inc.Mixed_5b, inc.Mixed_5c, inc.Mixed_5d,
            inc.Mixed_6a, inc.Mixed_6b, inc.Mixed_6c, inc.Mixed_6d, inc.Mixed_6e,
            inc.Mixed_7a, inc.Mixed_7b, inc.Mixed_7c,
            nn.AdaptiveAvgPool2d((1,1))
        )
        self.softmax_layers = nn.Sequential(inc.dropout, nn.Flatten(),
                                            inc.fc, nn.Softmax(dim=1))

    def forward(self, x, return_probs=False):
        x = F.interpolate(x, (299,299), mode="bilinear", align_corners=False)
        x = (x + 1.0) / 2.0
        feat = self.feat_layers(x).view(x.size(0), -1)
        if return_probs:
            probs = self.softmax_layers(self.feat_layers(
                F.interpolate(((x*2)-1 + 1)/2, (299,299), mode="bilinear",
                               align_corners=False)))
            return feat, probs
        return feat


def get_features(imgs, inception, bs=64):
    inception.eval()
    out = []
    for i in range(0, len(imgs), bs):
        b = imgs[i:i+bs].to(device)
        with torch.no_grad():
            out.append(inception(b).cpu().numpy())
    return np.concatenate(out, 0)


def compute_fid(rf, ff):
    rf, ff = rf.astype(np.float64), ff.astype(np.float64)
    mu_r, mu_f = rf.mean(0), ff.mean(0)
    sg_r = np.cov(rf, rowvar=False) + np.eye(rf.shape[1])*1e-6
    sg_f = np.cov(ff, rowvar=False) + np.eye(ff.shape[1])*1e-6
    diff = mu_r - mu_f
    cov, _ = linalg.sqrtm(sg_r @ sg_f, disp=False)
    if np.iscomplexobj(cov): cov = cov.real
    return float(abs(diff @ diff + np.trace(sg_r + sg_f - 2*cov)))


def _manifold_radii(feats, k=3):
    n = len(feats)
    ft = torch.tensor(feats, dtype=torch.float32)
    radii = torch.zeros(n)
    for i in range(0, n, 512):
        b = ft[i:i+512]
        d = torch.cdist(b, ft)
        radii[i:i+len(b)] = torch.topk(d, k=k+1, largest=False).values[:,-1]
    return radii.numpy()


def compute_precision_recall(real_f, fake_f, k=3):
    rr = _manifold_radii(real_f, k)
    fr = _manifold_radii(fake_f, k)
    rt = torch.tensor(real_f, dtype=torch.float32)
    ft = torch.tensor(fake_f, dtype=torch.float32)
    prec_in = 0
    for i in range(0, len(ft), 512):
        fb = ft[i:i+512]
        inside = (torch.cdist(fb, rt) <= torch.tensor(rr)).any(dim=1)
        prec_in += inside.sum().item()
    rec_in = 0
    for i in range(0, len(rt), 512):
        rb = rt[i:i+512]
        inside = (torch.cdist(rb, ft) <= torch.tensor(fr)).any(dim=1)
        rec_in += inside.sum().item()
    return prec_in / len(fake_f), rec_in / len(real_f)


def calc_metrics(G, loader, inception, n=None):
    """[FIX-3] FID pool = args.fid_pool (10000)"""
    if n is None: n = args.fid_pool
    print(f"    Computing FID (pool={n})...")
    real_imgs = []
    for imgs, _ in loader:
        real_imgs.append(imgs)
        if sum(x.size(0) for x in real_imgs) >= n: break
    real_imgs = torch.cat(real_imgs)[:n]

    was_training = G.training
    G.eval()
    fake_imgs, done = [], 0
    while done < n:
        cur = min(args.batch_size, n-done)
        z = torch.randn(cur, args.nz, 1, 1, device=device)
        with torch.no_grad():
            fake_imgs.append(G(z).cpu())
        done += cur
    G.train(was_training)
    fake_imgs = torch.cat(fake_imgs)[:n]

    rf = get_features(real_imgs, inception)
    ff = get_features(fake_imgs, inception)
    fid = compute_fid(rf, ff)

    # Precision & Recall (use 2048 subset for speed)
    pr_n = min(n, 2048)
    prec, rec = compute_precision_recall(rf[:pr_n], ff[:pr_n])

    print(f"    FID: {fid:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f}")
    return fid, prec, rec


# ─────────────────────────────────────────────────────────────────────────────
# TRAINING LOOP
# ─────────────────────────────────────────────────────────────────────────────

def train():
    loader = get_dataloader()

    img_size = 32 if args.dataset == "cifar10" else 64
    G = Generator(args.nz, args.ngf, img_size=img_size).to(device)
    D = Discriminator(args.ndf, img_size=img_size).to(device)

    print(f"G params: {sum(p.numel() for p in G.parameters()):,}")
    print(f"D params: {sum(p.numel() for p in D.parameters()):,}")

    # [FIX-2] SAME optimizer for ALL losses
    optG = optim.Adam(G.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    optD = optim.Adam(D.parameters(), lr=args.lr, betas=(args.beta1, args.beta2))
    print(f"Optimizer: Adam lr={args.lr}, beta=({args.beta1},{args.beta2}), n_critic={args.n_critic}")

    # Load Inception
    print("Loading Inception-v3...")
    inception = InceptionModel().to(device).eval()

    # CSV logger
    csv_path = os.path.join(out_dir, "log.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch","d_loss","g_loss","fid","precision","recall",
                         "mode_var","epoch_time_sec"])

    fixed_z = torch.randn(64, args.nz, 1, 1, device=device)
    best_fid = float("inf")

    for epoch in range(1, args.epochs+1):
        t0 = time.time()
        d_losses, g_losses = [], []

        for real, _ in loader:
            real = real.to(device)
            b    = real.size(0)

            # Discriminator
            for _ in range(args.n_critic):
                z    = torch.randn(b, args.nz, 1, 1, device=device)
                fake = G(z).detach()
                optD.zero_grad()
                dloss = d_loss_fn(D, real, fake)
                dloss.backward()
                # [FIX-10] WGAN: clip backbone params only
                if args.loss == "wgan":
                    for p in D.backbone_params():
                        p.data.clamp_(-0.01, 0.01)
                optD.step()
                d_losses.append(dloss.item())

            # Generator
            z    = torch.randn(b, args.nz, 1, 1, device=device)
            fake = G(z)
            optG.zero_grad()
            gloss = g_loss_fn(D, fake)
            gloss.backward()
            optG.step()
            g_losses.append(gloss.item())

        avg_d = float(np.mean(d_losses))
        avg_g = float(np.mean(g_losses))
        elapsed = time.time() - t0

        # Mode variance (pixel space)
        with torch.no_grad():
            sv = G(torch.randn(64, args.nz, 1, 1, device=device))
        mode_var = float(np.var(sv.cpu().numpy()))

        # FID every fid_every epochs and final epoch
        fid = prec = rec = ""
        if epoch % args.fid_every == 0 or epoch == args.epochs:
            fid_v, prec_v, rec_v = calc_metrics(G, loader, inception)
            fid, prec, rec = fid_v, prec_v, rec_v
            # Save best checkpoint by FID
            if fid_v < best_fid:
                best_fid = fid_v
                torch.save(G.state_dict(), os.path.join(out_dir,"checkpoints","G_best.pth"))
                torch.save(D.state_dict(), os.path.join(out_dir,"checkpoints","D_best.pth"))

        # Save sample grid
        with torch.no_grad():
            G.eval()
            grid = G(fixed_z)
            G.train()
        save_image(grid, os.path.join(out_dir,"samples",f"ep{epoch:04d}.png"),
                   normalize=True, nrow=8)

        # Log
        with open(csv_path, "a", newline="") as f:
            csv.writer(f).writerow([epoch, round(avg_d,6), round(avg_g,6),
                                    fid, prec, rec, round(mode_var,6),
                                    round(elapsed,2)])

        fid_str = f" | FID:{fid:.2f} P:{prec:.3f} R:{rec:.3f}" if fid != "" else ""
        print(f"[{epoch:4d}/{args.epochs}] D:{avg_d:.4f} G:{avg_g:.4f} "
              f"MV:{mode_var:.4f} t:{elapsed:.1f}s{fid_str}")

    # Save final model
    torch.save(G.state_dict(), os.path.join(out_dir,"checkpoints","G_final.pth"))
    torch.save(D.state_dict(), os.path.join(out_dir,"checkpoints","D_final.pth"))
    print(f"\nDone! Results: {out_dir}")


if __name__ == "__main__":
    print("="*60)
    print(f"Dataset : {args.dataset}")
    print(f"Loss    : {args.loss}" + (f"  alpha={args.alpha}" if args.loss=="hybrid" else ""))
    print(f"Seed    : {args.seed}")
    print(f"Epochs  : {args.epochs}")
    print(f"FID pool: {args.fid_pool}")
    print("="*60)
    train()
