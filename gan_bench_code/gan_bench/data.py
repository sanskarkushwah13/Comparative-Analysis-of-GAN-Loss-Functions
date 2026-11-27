"""Dataset loading with a one-time uint8 cache (64x64 RGB).

CIFAR-10  : torchvision (auto-download), official train/test split.
EuroSAT   : torchvision RGB version (auto-download), fixed 80/20 split (seed 0).
CheXpert  : local copy (CheXpert-v1.0-small). Frontal views only, split by patient
            (md5 hash of patient id: 90% train / 10% test). Labels are NOT used for
            GAN training (unconditional generation); they are only used by downstream.py.
"""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image

try:
    _BILINEAR = Image.Resampling.BILINEAR
except AttributeError:  # old Pillow
    _BILINEAR = Image.BILINEAR


def _to_u8(img, size):
    return np.asarray(img.convert("RGB").resize((size, size), _BILINEAR), dtype=np.uint8)


def _load_cifar10(root, split, size):
    from torchvision.datasets import CIFAR10
    ds = CIFAR10(str(root), train=(split == "train"), download=True)
    x = np.stack([_to_u8(Image.fromarray(a), size) for a in ds.data])
    return x, np.asarray(ds.targets, dtype=np.int64)


def _load_eurosat(root, split, size):
    from torchvision.datasets import EuroSAT
    ds = EuroSAT(str(root), download=True)
    n = len(ds)
    perm = np.random.RandomState(0).permutation(n)
    n_tr = int(0.8 * n)
    idx = perm[:n_tr] if split == "train" else perm[n_tr:]
    xs, ys = [], []
    for i in idx:
        img, y = ds[int(i)]
        xs.append(_to_u8(img, size))
        ys.append(y)
    return np.stack(xs), np.asarray(ys, dtype=np.int64)


def _load_chexpert(chex_root, split, size, label_col, max_images):
    import pandas as pd
    from tqdm import tqdm
    root = Path(chex_root)
    df = pd.read_csv(root / "train.csv")
    df = df[df["Frontal/Lateral"] == "Frontal"].copy()
    df["patient"] = df["Path"].str.extract(r"(patient\d+)")[0]
    h = df["patient"].map(lambda s: int(hashlib.md5(s.encode()).hexdigest(), 16) % 100)
    df = df[h < 90] if split == "train" else df[h >= 90]
    if max_images and split == "train" and len(df) > max_images:
        df = df.sample(n=max_images, random_state=0)

    def resolve(p):
        for b in (root.parent, root, root.parent.parent):
            q = b / p
            if q.exists():
                return q
        return root / Path(*Path(p).parts[1:])

    xs = []
    for p in tqdm(df["Path"].tolist(), desc=f"chexpert-{split}"):
        im = Image.open(resolve(p))
        im.draft("L", (size * 4, size * 4))  # fast JPEG decode at reduced size
        xs.append(_to_u8(im.convert("L"), size))
    y = df[label_col].fillna(-1).astype(int).to_numpy()  # -1 = missing/uncertain (ignored)
    y = np.where(y == 1, 1, np.where(y == 0, 0, -1)).astype(np.int64)
    return np.stack(xs), y


def load_arrays(name, split, data_root, chexpert_root=None, size=64,
                max_images=None, label_col="Cardiomegaly"):
    """Returns (x uint8 NHWC, y int64). Cached under <data_root>/cache."""
    data_root = Path(data_root)
    tag = f"{name}_{split}_{size}" + (f"_{max_images}" if (max_images and split == "train") else "")
    if name == "chexpert":
        tag += f"_{label_col}"
    cache = data_root / "cache" / f"{tag}.npz"
    if cache.exists():
        d = np.load(cache)
        return d["x"], d["y"]
    cache.parent.mkdir(parents=True, exist_ok=True)
    if name == "cifar10":
        x, y = _load_cifar10(data_root, split, size)
    elif name == "eurosat":
        x, y = _load_eurosat(data_root, split, size)
    elif name == "chexpert":
        if chexpert_root is None:
            raise ValueError("--chexpert_root is required for dataset=chexpert")
        x, y = _load_chexpert(chexpert_root, split, size, label_col, max_images)
    else:
        raise ValueError(name)
    np.savez(cache, x=x, y=y)
    return x, y
