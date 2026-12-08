"""
QNIE (Quadruple Neutrosophic Image Enhancement) for building enhanced YOLO datasets.

Reference: M.S. Kumar and N.R. Babu, "Underwater waste detection via quadruple neutrosophic image
enhancement for marine environmental monitoring", Marine Pollution Bulletin 227 (2026) 119478.

Pipeline (Fig. 1):
    RGB -> color compensation (Sec. 4.1, Eq. 6-9 + gray world)
        -> HSV (Sec. 4.2, piecewise formula)
        -> value channel normalized to [0, 1] (Eq. 1, membership mu)
        -> fuzzy complement nu(alpha, beta)
        -> quadruple neutrosophic set T, F, C, I (Sec. 3, Eq. 4)
        -> V' = chi1 T - chi2 F + chi3 C - chi4 I, sum(chi) = 1
        -> (alpha*, beta*) = argmax entropy(V') per image (Eq. 10)
        -> H + S + V' -> RGB (Sec. 4.2, psi formula)
"""

from __future__ import annotations

import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

COMBOS = {
    "red": ("r", "g", "b"),
    "yellow": ("r", "y", "b"),
    "green": ("y", "g", "b"),
    "blue": ("r", "g", "y"),
}

SPLIT_KEYS = {"train": "train", "valid": "val", "val": "val", "test": "test"}

@dataclass
class QNIEParams:
    combo: str = "red"
    zeta: float = 0.5
    eta: float = 0.5
    chi: tuple = (0.55, 0.15, 0.15, 0.15)
    grid_step: float = 0.05
    levels: int = 256

    def __post_init__(self):
        if self.combo not in (*COMBOS, "adaptive"):
            raise ValueError(f"combo must be one of {[*COMBOS, 'adaptive']}")
        if not (0 < self.zeta <= 1 and 0 < self.eta <= 1):
            raise ValueError("zeta and eta must be in (0, 1]")
        if not 0 < self.grid_step <= 1:
            raise ValueError("grid_step must be in (0, 1]")
        self.chi = tuple(float(c) for c in self.chi)
        if len(self.chi) != 4 or min(self.chi) < 0 or abs(sum(self.chi) - 1) > 1e-6:
            raise ValueError("chi must be 4 non-negative values that sum to 1")

    @classmethod
    def from_dict(cls, d: dict) -> "QNIEParams":
        keys = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in keys})

    def to_dict(self) -> dict:
        return asdict(self)

def color_compensation(rgb: np.ndarray, combo: str = "red") -> tuple[np.ndarray, str]:
    """Sec. 4.1: Eq. (6)-(9) channel compensation, then gray-world balance. rgb float32 in [0, 1]."""
    er, eg, eb = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mr, mg, mb = float(er.mean()), float(eg.mean()), float(eb.mean())
    lam = float(eg.std()) / (float(er.std()) + float(eb.std()) + 1e-6)

    if combo == "adaptive":
        combo = ("red", "green", "blue")[int(np.argmin([mr, mg, mb]))]

    vr = er + lam * (mg - mr) * (1 - er) * eg
    vb = eb + lam * (mg - mb) * (1 - eb) * eg
    vg = eg + lam * (mr - mg) * (1 - eg) * er + lam * (mb - mg) * (1 - eg) * eb
    half = (vr + vg) / 2
    vy = half + lam * (mb - (mr + mg) / 2) * (1 - half) * eb

    channels = {"r": vr, "g": vg, "b": vb, "y": vy}
    comp = np.stack([channels[k] for k in COMBOS[combo]], axis=-1)

    means = comp.reshape(-1, 3).mean(0)
    balanced = comp * (means.mean() / (means + 1e-6))
    return np.clip(balanced, 0, 1).astype(np.float32), combo

def rgb_to_hsv(rgb: np.ndarray):
    """Sec. 4.2: RGB in [0, 1] -> H in degrees [0, 360), S, V. H = 0 where max = min (undefined)."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx = rgb.max(-1)
    mn = rgb.min(-1)
    d = mx - mn
    safe = np.where(d > 0, d, 1.0)
    is_r = (mx == r) & (d > 0)
    is_g = (mx == g) & (d > 0) & ~is_r
    is_b = (d > 0) & ~is_r & ~is_g
    h = np.zeros_like(mx)
    h = np.where(is_r & (g >= b), 60.0 * (g - b) / safe + 0.0, h)
    h = np.where(is_r & (g < b), 60.0 * (g - b) / safe + 360.0, h)
    h = np.where(is_g, 60.0 * (b - r) / safe + 120.0, h)
    h = np.where(is_b, 60.0 * (r - g) / safe + 240.0, h)
    s = np.where(mx > 0, d / np.where(mx > 0, mx, 1.0), 0.0)
    return h.astype(np.float32), s.astype(np.float32), mx.astype(np.float32)

def hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Sec. 4.2: (H, S, V') -> RGB in [0, 1] with psi1 = V S, psi2 = psi1 (1 - |(H/60) mod 2 - 1|), psi3 = V - psi1."""
    psi1 = v * s
    psi2 = psi1 * (1 - np.abs(np.mod(h / 60.0, 2) - 1))
    psi3 = v - psi1
    sector = np.clip((h // 60).astype(np.int64), 0, 5)
    zero = np.zeros_like(psi1)
    table = [
        (psi1, psi2, zero),
        (psi2, psi1, zero),
        (zero, psi1, psi2),
        (zero, psi2, psi1),
        (psi2, zero, psi1),
        (psi1, zero, psi2),
    ]
    out = np.zeros(h.shape + (3,), dtype=np.float32)
    for k, (rr, gg, bb) in enumerate(table):
        m = sector == k
        out[..., 0] = np.where(m, rr, out[..., 0])
        out[..., 1] = np.where(m, gg, out[..., 1])
        out[..., 2] = np.where(m, bb, out[..., 2])
    return np.clip(out + psi3[..., None], 0, 1)

def membership(value: np.ndarray) -> np.ndarray:
    """Eq. (1): mu = value channel linearly normalized to [0, 1]."""
    lo, hi = float(value.min()), float(value.max())
    if hi - lo < 1e-12:
        return np.zeros_like(value, dtype=np.float32)
    return ((value - lo) / (hi - lo)).astype(np.float32)

def fuzzy_complement(mu, alpha, beta):
    """Fig. 1 fuzzy complementary function: nu = ((1 - mu^alpha) / (1 + beta mu^alpha))^(1/alpha) = falsity."""
    m = np.power(np.clip(mu, 0, 1), alpha)
    return np.power(np.clip((1 - m) / (1 + beta * m), 0, None), 1 / alpha)

def neutrosophic_components(falsity, zeta: float, eta: float) -> dict:
    """Sec. 3 / Eq. (4): T = 1 - F, C = zeta T F, I = |T - F| + eta C."""
    truth = 1 - falsity
    contradiction = zeta * truth * falsity
    ignorance = np.abs(truth - falsity) + eta * contradiction
    return {"truth": truth, "falsity": falsity, "contradiction": contradiction, "ignorance": ignorance}

def fuse(components: dict, chi) -> np.ndarray:
    """V' = chi1 T - chi2 F + chi3 C - chi4 I (before normalization)."""
    c1, c2, c3, c4 = chi
    return (c1 * components["truth"] - c2 * components["falsity"]
            + c3 * components["contradiction"] - c4 * components["ignorance"])

def enhancement_curve(mu, alpha, beta, params: QNIEParams) -> np.ndarray:
    return fuse(neutrosophic_components(fuzzy_complement(mu, alpha, beta), params.zeta, params.eta), params.chi)

def optimal_alpha_beta(mu: np.ndarray, params: QNIEParams):
    """Eq. (10): (alpha*, beta*) = argmax entropy(V') over alpha, beta in (0, 1].

    Evaluated exactly on the levels intensity levels of mu weighted by its histogram.
    Returns alpha*, beta*, entropy, and the normalized V' value for every intensity level.
    """
    n = params.levels
    levels = np.linspace(0.0, 1.0, n)
    hist = np.bincount(np.clip(np.rint(mu * (n - 1)), 0, n - 1).astype(np.int64).ravel(), minlength=n)
    present = hist > 0
    p_in = hist / hist.sum()

    grid = np.round(np.arange(params.grid_step, 1.0 + 1e-9, params.grid_step), 6)
    y = enhancement_curve(levels[None, None, :], grid[:, None, None], grid[None, :, None], params)

    y_present = np.where(present, y, np.nan)
    lo = np.nanmin(y_present, axis=-1, keepdims=True)
    hi = np.nanmax(y_present, axis=-1, keepdims=True)
    span = hi - lo
    yn = np.clip((y - lo) / np.where(span > 1e-6, span, 1.0), 0, 1)

    bins = np.rint(yn * (n - 1)).astype(np.int64)
    offset = (np.arange(bins.shape[0] * bins.shape[1]) * n).reshape(bins.shape[:2] + (1,))
    p_out = np.bincount((bins + offset).ravel(), weights=np.broadcast_to(p_in, bins.shape).ravel(), minlength=bins.size).reshape(bins.shape)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -np.nansum(np.where(p_out > 0, p_out * np.log2(p_out), 0.0), axis=-1)
    ent = np.where(span[..., 0] > 1e-6, ent, -np.inf)

    i, j = np.unravel_index(int(np.argmax(ent)), ent.shape)
    return float(grid[i]), float(grid[j]), float(ent[i, j]), yn[i, j]

def qnie(img_rgb: np.ndarray, params: QNIEParams | None = None, keep_intermediate: bool = False) -> dict:
    """Full QNIE of Fig. 1 on one uint8 RGB image. Returns a dict with enhanced (uint8 RGB) and the choices."""
    params = params or QNIEParams()
    corrected, combo = color_compensation(img_rgb.astype(np.float32) / 255.0, params.combo)
    hue, sat, val = rgb_to_hsv(corrected)
    mu = membership(val)
    alpha, beta, ent, curve = optimal_alpha_beta(mu, params)
    v_prime = np.interp(mu, np.linspace(0.0, 1.0, params.levels), curve).astype(np.float32)
    enhanced = np.clip(np.rint(hsv_to_rgb(hue, sat, v_prime) * 255.0), 0, 255).astype(np.uint8)

    out = {"enhanced": enhanced, "combo": combo, "alpha": alpha, "beta": beta, "entropy_v": ent}
    if keep_intermediate:
        components = neutrosophic_components(fuzzy_complement(mu, alpha, beta), params.zeta, params.eta)
        out.update({"input": img_rgb, "color_corrected": np.clip(np.rint(corrected * 255), 0, 255).astype(np.uint8),
                    "hue": hue, "saturation": sat, "value": val, "membership": mu,
                    "v_prime": v_prime, **components})
    return out

def enhance(img_rgb: np.ndarray, params: QNIEParams | None = None) -> np.ndarray:
    return qnie(img_rgb, params)["enhanced"]

def read_rgb(path) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Gagal membaca gambar: {path}")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

def write_rgb(path, img_rgb: np.ndarray, quality: int = 95):
    ext = Path(path).suffix.lower() or ".jpg"
    ok, buf = cv2.imencode(ext, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise ValueError(f"Gagal menulis gambar: {path}")
    buf.tofile(str(path))

def split_dirs(root) -> dict:
    """Split folder -> (images dir, labels dir) for every split that has an images folder."""
    return {d.name: (d / "images", d / "labels")
            for d in sorted(p for p in Path(root).iterdir() if p.is_dir()) if (d / "images").is_dir()}

def list_images(folder) -> list[Path]:
    return sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in IMAGE_EXTS)

def _process(src_img: Path, dst_img: Path, src_lbl: Path, dst_lbl: Path, params: QNIEParams, quality: int):
    write_rgb(dst_img, enhance(read_rgb(src_img), params), quality)
    if src_lbl.is_file():
        shutil.copy2(src_lbl, dst_lbl)

def build_qnie_dataset(src_dir, dst_dir, params: QNIEParams, overwrite: bool = False, workers: int = 1,
                       quality: int = 95, progress_every: int = 500):
    """
    QNIE every image of a YOLO dataset. Labels copied unchanged (photometric change only).
    """
    src, dst = Path(src_dir), Path(dst_dir)
    if not (src / "data.yaml").is_file():
        raise FileNotFoundError(f"data.yaml tidak ditemukan di {src}")

    info_path = dst / "enhancement.json"
    if dst.exists() and any(dst.iterdir()):
        old = json.loads(info_path.read_text(encoding="utf-8")).get("params") if info_path.is_file() else None
        same = bool(old) and not old.get("per_image_chi", False) and QNIEParams.from_dict(old) == params
        if same and not overwrite:
            print(f"{dst} sudah ada dengan parameter yang sama, dilewati.")
            return dst
        if not same and not overwrite:
            raise FileExistsError(f"{dst} sudah ada dengan parameter berbeda ({old}). Set overwrite=True.")
        shutil.rmtree(dst)

    splits = split_dirs(src)
    jobs = []
    for split, (img_dir, lbl_dir) in splits.items():
        (dst / split / "images").mkdir(parents=True, exist_ok=True)
        (dst / split / "labels").mkdir(parents=True, exist_ok=True)
        for p in list_images(img_dir):
            jobs.append((p, dst / split / "images" / p.name, lbl_dir / f"{p.stem}.txt", dst / split / "labels" / f"{p.stem}.txt"))

    def run(job):
        _process(*job, params, quality)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for _ in pool.map(run, jobs):
            done += 1
            if progress_every and done % progress_every == 0:
                print(f"  {done}/{len(jobs)} gambar")

    cfg = yaml.safe_load((src / "data.yaml").read_text(encoding="utf-8"))
    names = cfg["names"]
    data = {}
    for key in ("train", "val", "test"):
        for split in splits:
            if SPLIT_KEYS.get(split) == key and key not in data:
                data[key] = f"{split}/images"
    data["nc"] = len(names)
    data["names"] = names
    (dst / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    info_path.write_text(json.dumps({"source": str(src.resolve()), "method": "QNIE (re-implementation)", "params": params.to_dict(), "jpeg_quality": quality, "images": len(jobs)}, indent=2), encoding="utf-8")
    print(f"Selesai: {len(jobs)} gambar -> {dst}")
    return dst

def verify_dataset(src_dir, dst_dir) -> list[dict]:
    """Per split: images, labels paired with an image, and orphan labels (no image) in source and destination."""
    def count(img_dir: Path, lbl_dir: Path):
        stems = {p.stem for p in list_images(img_dir)} if img_dir.is_dir() else set()
        labels = {p.stem for p in lbl_dir.glob("*.txt")} if lbl_dir.is_dir() else set()
        return len(stems), len(labels & stems), len(labels - stems)

    rows = []
    dst_splits = split_dirs(dst_dir)
    for split, (img_dir, lbl_dir) in split_dirs(src_dir).items():
        d_img, d_lbl = dst_splits.get(split, (Path(dst_dir) / split / "images", Path(dst_dir) / split / "labels"))
        s_img, s_lbl, s_orphan = count(img_dir, lbl_dir)
        d_img_n, d_lbl_n, d_orphan = count(d_img, d_lbl)
        rows.append({"split": split, "src_images": s_img, "dst_images": d_img_n, "src_labels": s_lbl, "dst_labels": d_lbl_n, "src_orphan_labels": s_orphan, "dst_orphan_labels": d_orphan})
    return rows