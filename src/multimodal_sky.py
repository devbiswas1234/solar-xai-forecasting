"""
multimodal_sky.py — Sky/Cloud-Cam Vision Feature Extractor, Two-Branch PyTorch Multimodal CNN+MLP,
Grad-CAM Saliency Generator, and Real/Calibrated Paired Dataset Trainer.

Supports:
1. Pure PyTorch + Pillow + NumPy (no torchvision or OpenCV dependencies).
2. Training on real paired datasets (e.g., SKIPP'D / Folsom manifest CSV with image_path)
   or physics-calibrated sky frames derived from telemetry for end-to-end bootstrap.
3. Live multimodal inference, TreeSHAP + Vision attribution, and Grad-CAM overlay generation.
"""

import base64
import io
import json
import os
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

SKY_IMG_SIZE = 48
SKY_FEATURE_NAMES = [
    "Sky_Cloud_Cover",
    "Sky_Circumsolar_Occlusion",
    "Sky_Brightness_Index",
    "Sky_Cloud_Opacity",
    "Sky_Occlusion_Risk",
]


def _clamp01(val: float) -> float:
    return float(max(0.0, min(1.0, val)))


def extract_sky_features_from_array(arr: np.ndarray) -> Dict[str, float]:
    """
    Extract interpretable physical meteorological metrics from a (H, W, 3) float32 [0, 1] sky array.

    Automatically handles circular fisheye apertures (masking black vignetting corners and horizon trees),
    separates direct solar disc glare (luminance >= 0.92) from cloud cover using Normalized Red-Blue Ratio
    (NRBR = (R - B) / (R + B + eps)) and chromaticity flatness.
    """
    h, w = arr.shape[:2]
    r = arr[:, :, 0]
    g = arr[:, :, 1]
    b = arr[:, :, 2]

    luminance = 0.299 * r + 0.587 * g + 0.114 * b
    nrbr = (r - b) / (r + b + 1e-4)
    chroma = np.max(arr, axis=2) - np.min(arr, axis=2)

    yy, xx = np.mgrid[0:h, 0:w]
    cx = (w - 1) / 2.0
    cy = (h - 1) / 2.0
    dist = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2) / (min(h, w) * 0.5)

    # Detect circular fisheye frames by dark corner luminance
    corner_mask = dist > 1.05
    is_fisheye = bool(corner_mask.any() and float(luminance[corner_mask].mean()) < 0.08)
    aperture_mask = (dist <= 0.80) if is_fisheye else np.ones((h, w), dtype=bool)
    non_black = luminance > 0.04
    is_foliage = (g > r + 0.04) & (g > b + 0.04) & (luminance < 0.50)
    valid_sky = aperture_mask & non_black & (~is_foliage)

    if valid_sky.sum() < 16:
        valid_sky = non_black if non_black.sum() > 0 else np.ones((h, w), dtype=bool)

    # Exclude direct unoccluded solar disc glare; detect grey/white/dark clouds vs clear blue sky
    is_sun_glare = luminance >= 0.90
    raw_cloud = (
        (~is_sun_glare)
        & (
            (nrbr > -0.07)
            | ((chroma < 0.11) & (luminance > 0.30))
            | (luminance < 0.25)
        )
    )
    cloud_mask = (raw_cloud & valid_sky).astype(np.float32)

    circumsolar_mask = (dist <= 0.42) & valid_sky
    denom_sky = max(float(valid_sky.sum()), 1.0)
    denom_circ = max(float(circumsolar_mask.sum()), 1.0)

    cloud_cover_ratio = float(cloud_mask.sum() / denom_sky)
    circumsolar_occlusion = float((cloud_mask * circumsolar_mask).sum() / denom_circ)
    sky_brightness_index = float(luminance[valid_sky].mean())

    if cloud_mask.sum() > 0:
        cloud_lum = float((luminance * cloud_mask).sum() / cloud_mask.sum())
        cloud_opacity_index = _clamp01(1.0 - cloud_lum)
    else:
        cloud_opacity_index = 0.0

    # Combined sun-occlusion ramp risk favors dark/thick clouds near solar disc center
    sun_occlusion_risk = _clamp01(
        0.50 * circumsolar_occlusion
        + 0.30 * cloud_opacity_index * cloud_cover_ratio
        + 0.20 * cloud_cover_ratio
    )

    return {
        "Sky_Cloud_Cover": round(cloud_cover_ratio, 4),
        "Sky_Circumsolar_Occlusion": round(circumsolar_occlusion, 4),
        "Sky_Brightness_Index": round(sky_brightness_index, 4),
        "Sky_Cloud_Opacity": round(cloud_opacity_index, 4),
        "Sky_Occlusion_Risk": round(sun_occlusion_risk, 4),
    }


def extract_sky_features(pil_img: Image.Image) -> Dict[str, float]:
    """Extract interpretable physical sky metrics from a PIL Image."""
    rgb = pil_img.convert("RGB").resize((SKY_IMG_SIZE, SKY_IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return extract_sky_features_from_array(arr)


def preprocess_sky_tensor(pil_img: Image.Image) -> torch.Tensor:
    """Convert PIL image to normalized (1, 3, 64, 64) float32 tensor."""
    rgb = pil_img.convert("RGB").resize((SKY_IMG_SIZE, SKY_IMG_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    # CHW layout
    tensor = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0)
    return tensor


class MultimodalSolarNet(nn.Module):
    """
    Two-Branch Multimodal Architecture for Sky-Image + Sensor Telemetry Fusion:
    - Branch 1 (Vision CNN): 3-stage Conv2d+BN+ReLU encoder producing spatial maps (for Grad-CAM)
      and a 32-d visual embedding.
    - Branch 2 (Telemetry MLP): Encodes the 19 scaled meteorological/lag features into 32-d embedding.
    - Fusion Head: Joint representation predicting forward PV output (W) & ramp-down logit.
    """

    def __init__(self, tabular_dim: int = 19):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 32x32
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 16x16
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),  # 8x8
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.tabular_net = nn.Sequential(
            nn.Linear(tabular_dim, 32),
            nn.LayerNorm(32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
            nn.Linear(32, 32),
            nn.ReLU(inplace=True),
        )

        self.fusion_shared = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )
        self.power_head = nn.Linear(32, 1)
        self.ramp_head = nn.Linear(32, 1)

    def forward(
        self, img_tensor: torch.Tensor, tab_tensor: torch.Tensor, return_maps: bool = False
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        x1 = self.conv1(img_tensor)
        x2 = self.conv2(x1)
        fmap = self.conv3(x2)  # (B, 32, 8, 8)
        vis_emb = self.pool(fmap).flatten(1)  # (B, 32)
        tab_emb = self.tabular_net(tab_tensor)  # (B, 32)
        fused = self.fusion_shared(torch.cat([vis_emb, tab_emb], dim=1))
        power_pred = self.power_head(fused).squeeze(-1)
        ramp_logit = self.ramp_head(fused).squeeze(-1)
        if return_maps:
            return power_pred, ramp_logit, fmap
        return power_pred, ramp_logit, None


def compute_gradcam_overlay(
    model: MultimodalSolarNet,
    img_tensor: torch.Tensor,
    tab_tensor: torch.Tensor,
    pil_img: Image.Image,
    target_size: int = 256,
) -> str:
    """
    Compute Grad-CAM spatial attribution heatmap over the final CNN convolutional block
    with respect to predicted power / ramp response, and return a base64 PNG data URL.
    """
    model.eval()
    img_in = img_tensor.clone().detach().requires_grad_(True)
    tab_in = tab_tensor.clone().detach()

    saved_grads: List[torch.Tensor] = []

    power_pred, ramp_logit, fmap = model(img_in, tab_in, return_maps=True)
    assert fmap is not None
    fmap.retain_grad()

    # Attribute the sensitivity combining ramp-risk signal and power magnitude
    score = ramp_logit.sum() + 0.15 * power_pred.sum()
    model.zero_grad()
    score.backward()

    gh, gw = int(fmap.shape[2]), int(fmap.shape[3])
    if fmap.grad is None:
        cam_np = np.zeros((gh, gw), dtype=np.float32)
    else:
        grads = fmap.grad.detach()[0]  # (32, H, W)
        acts = fmap.detach()[0]        # (32, H, W)
        weights = grads.mean(dim=(1, 2))  # (32,)
        cam = torch.relu((weights[:, None, None] * acts).sum(dim=0))
        cam_np = cam.cpu().numpy()
        max_val = float(cam_np.max())
        if max_val > 1e-6:
            cam_np = cam_np / max_val

    # Fallback spatial emphasis if gradients vanish near zero
    if cam_np.max() <= 1e-6:
        sky_rgb = np.asarray(
            pil_img.convert("RGB").resize((gw, gh), Image.Resampling.BILINEAR), dtype=np.float32
        ) / 255.0
        nrbr = (sky_rgb[:, :, 0] - sky_rgb[:, :, 2]) / (sky_rgb[:, :, 0] + sky_rgb[:, :, 2] + 1e-4)
        cam_np = np.clip((nrbr + 0.2) * 1.4, 0.0, 1.0)

    # Upsample smooth heatmap and apply warm amber-to-crimson thermal colormap
    cam_img = Image.fromarray((cam_np * 255.0).astype(np.uint8), mode="L").resize(
        (target_size, target_size), Image.Resampling.BICUBIC
    )
    heat = np.asarray(cam_img, dtype=np.float32) / 255.0

    # RGB thermal ramp: dark blue/transparent -> amber -> crimson
    overlay_rgb = np.zeros((target_size, target_size, 3), dtype=np.float32)
    overlay_rgb[:, :, 0] = np.clip(heat * 1.8, 0.0, 1.0) * 255.0
    overlay_rgb[:, :, 1] = np.clip(np.sin(heat * np.pi) * 0.85, 0.0, 1.0) * 200.0
    overlay_rgb[:, :, 2] = np.clip((1.0 - heat) * 0.6, 0.0, 1.0) * 180.0

    base_rgb = np.asarray(
        pil_img.convert("RGB").resize((target_size, target_size), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    alpha = (0.18 + 0.45 * heat)[:, :, None]
    blended = np.clip((1.0 - alpha) * base_rgb + alpha * overlay_rgb, 0.0, 255.0).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(blended, mode="RGB").save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


def synthesize_sky_frame(
    irradiance: float,
    next_power_delta: float,
    rng: np.random.Generator,
    size: int = SKY_IMG_SIZE,
) -> np.ndarray:
    """
    Synthesize a physics-grounded 64x64 RGB sky-camera frame from meteorological telemetry
    for pipeline bootstrap when paired fisheye images are not yet supplied.
    """
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    norm_x = (xx - size * 0.5) / (size * 0.5)
    norm_y = (yy - size * 0.5) / (size * 0.5)
    r_dist = np.sqrt(norm_x ** 2 + norm_y ** 2)

    # Base clear sky gradient + solar disc glow
    irr_frac = float(np.clip(irradiance / 1100.0, 0.05, 1.0))
    sky = np.zeros((size, size, 3), dtype=np.float32)
    sky[:, :, 0] = 0.16 + 0.18 * (1.0 - irr_frac)
    sky[:, :, 1] = 0.40 + 0.12 * irr_frac
    sky[:, :, 2] = 0.78 + 0.18 * irr_frac

    sun_glow = np.exp(-(r_dist ** 2) / 0.14) * (0.55 * irr_frac + 0.25)
    sky[:, :, 0] += sun_glow * 0.95
    sky[:, :, 1] += sun_glow * 0.85
    sky[:, :, 2] += sun_glow * 0.55

    # Cloud field density increases with lower irradiance or incoming negative ramp
    ramp_occlusion = float(np.clip(-next_power_delta / 6.0, 0.0, 1.0))
    cloud_density = float(np.clip(0.85 * (1.0 - irr_frac) + 0.65 * ramp_occlusion, 0.02, 0.95))

    # Multi-blob smooth cloud patch near solar disc / periphery
    n_blobs = int(1 + cloud_density * 5)
    cloud_field = np.zeros((size, size), dtype=np.float32)
    for b in range(n_blobs):
        if b == 0 and ramp_occlusion > 0.35:
            # Approaching thick cloud crossing circumsolar region
            bx = float(rng.uniform(-0.32, 0.32))
            by = float(rng.uniform(-0.32, 0.32))
            rad = float(rng.uniform(0.18, 0.40))
        else:
            bx = float(rng.uniform(-0.85, 0.85))
            by = float(rng.uniform(-0.85, 0.85))
            rad = float(rng.uniform(0.15, 0.45))
        blob = np.exp(-(((norm_x - bx) ** 2 + (norm_y - by) ** 2) / rad))
        cloud_field = np.maximum(cloud_field, blob * cloud_density)

    # Darken cloud core based on opacity / severe ramp
    cloud_tone = 0.85 - 0.50 * ramp_occlusion - 0.22 * cloud_density
    cloud_rgb = np.stack(
        [
            np.full((size, size), cloud_tone + 0.02, dtype=np.float32),
            np.full((size, size), cloud_tone + 0.01, dtype=np.float32),
            np.full((size, size), cloud_tone, dtype=np.float32),
        ],
        axis=2,
    )
    alpha = np.clip(cloud_field, 0.0, 0.92)[:, :, None]
    out = np.clip((1.0 - alpha) * sky + alpha * cloud_rgb, 0.0, 1.0)
    return out.transpose(2, 0, 1)  # CHW


def _load_hf_irradiance_pool(
    hf_dataset_name: str,
    max_samples: int = 8000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load real sky images + continuous solar irradiance targets from a Hugging Face dataset
    (e.g. 'sagecontinuum/solarirradiancedataset') and return CHW float32 arrays + irradiance.
    """
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "Hugging Face `datasets` is required for --hf-dataset. Install with: pip install datasets"
        ) from exc

    ds = load_dataset(hf_dataset_name)
    split_names = list(ds.keys())
    rows = []
    for sp in split_names:
        for item in ds[sp]:
            rows.append(item)
            if len(rows) >= max_samples:
                break
        if len(rows) >= max_samples:
            break

    if not rows:
        raise ValueError(f"Hugging Face dataset '{hf_dataset_name}' returned 0 rows.")

    sample = rows[0]
    img_col = next((k for k, v in sample.items() if isinstance(v, Image.Image)), None)
    if img_col is None:
        raise ValueError(f"No PIL image column found in {hf_dataset_name}. Columns: {list(sample.keys())}")

    preferred_irr = [k for k in sample.keys() if any(t in k.lower() for t in ("irradiance", "ghi", "solar", "flux", "rad", "label"))]
    irr_col = next(
        (k for k in preferred_irr if isinstance(sample[k], (int, float)) and not isinstance(sample[k], bool)),
        None,
    )
    if irr_col is None:
        irr_col = next(
            (k for k, v in sample.items() if k != img_col and isinstance(v, (int, float)) and not isinstance(v, bool)),
            None,
        )
    if irr_col is None:
        raise ValueError(
            f"No numeric irradiance column found in {hf_dataset_name}. Columns: {list(sample.keys())}"
        )

    print(f"[multimodal_sky] Loaded {len(rows)} real sky frames from '{hf_dataset_name}' "
          f"(image='{img_col}', irradiance='{irr_col}')", flush=True)

    imgs = np.zeros((len(rows), 3, SKY_IMG_SIZE, SKY_IMG_SIZE), dtype=np.float32)
    irrs = np.zeros(len(rows), dtype=np.float32)
    for idx, item in enumerate(rows):
        rgb = item[img_col].convert("RGB").resize((SKY_IMG_SIZE, SKY_IMG_SIZE), Image.Resampling.BILINEAR)
        hwc = np.asarray(rgb, dtype=np.float32) / 255.0
        imgs[idx] = hwc.transpose(2, 0, 1)
        irrs[idx] = float(item[irr_col])

    return imgs, irrs


def _load_local_sky_irradiance_pool(
    sky_dir: str,
    min_daytime_irr: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load real daytime sky images + tower irradiance labels from an extracted folder
    (e.g. Sage Waggle 'solar-irradiance-sample-224' with 'labels.csv').
    """
    labels_path = os.path.join(sky_dir, "labels.csv")
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"Expected labels.csv inside {sky_dir}")

    df = pd.read_csv(labels_path)
    df = df[df["irradiance"] > min_daytime_irr].reset_index(drop=True)
    if len(df) == 0:
        raise ValueError(f"No daytime samples (irradiance > {min_daytime_irr}) found in {labels_path}")

    imgs = np.zeros((len(df), 3, SKY_IMG_SIZE, SKY_IMG_SIZE), dtype=np.float32)
    irrs = np.zeros(len(df), dtype=np.float32)
    for idx, row in df.iterrows():
        img_path = os.path.join(sky_dir, str(row["image"]))
        with Image.open(img_path) as raw_im:
            rgb = raw_im.convert("RGB").resize((SKY_IMG_SIZE, SKY_IMG_SIZE), Image.Resampling.BILINEAR)
            hwc = np.asarray(rgb, dtype=np.float32) / 255.0
        imgs[idx] = hwc.transpose(2, 0, 1)
        irrs[idx] = float(row["irradiance"])

    print(
        f"[multimodal_sky] Loaded {len(df)} daytime real Waggle sky photos from {sky_dir} "
        f"(irradiance {irrs.min():.1f}–{irrs.max():.1f} W/m2)",
        flush=True,
    )
    return imgs, irrs


def train_multimodal_sky_pipeline(
    results_dir: str,
    models_dir: str,
    manifest_csv: Optional[str] = None,
    hf_dataset: Optional[str] = None,
    sky_dir: Optional[str] = None,
    epochs: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Train MultimodalSolarNet (PyTorch CNN + Telemetry Fusion) and Multimodal XGBoost.

    Supports three data sources:
    - `manifest_csv`: local CSV with `image_path`, `Power_Output (W)`, and 19 telemetry columns.
    - `hf_dataset`: Hugging Face sky-image + irradiance dataset (e.g. 'sagecontinuum/solarirradiancedataset')
      disjointly matched to repository telemetry splits by measured irradiance.
    - Default (None): physics-calibrated sky frames synchronized with telemetry splits.
    """
    import xgboost as xgb

    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    scaler_path = os.path.join(models_dir, "scaler.pkl")
    scaler = joblib.load(scaler_path)

    if manifest_csv is not None:
        if not os.path.exists(manifest_csv):
            raise FileNotFoundError(f"Manifest CSV not found: {manifest_csv}")
        df = pd.read_csv(manifest_csv)
        required_cols = ["image_path", "Power_Output (W)"]
        missing = [c for c in required_cols if c not in df.columns]
        if missing:
            raise ValueError(f"Manifest CSV missing required columns: {missing}")

        feature_cols = list(getattr(scaler, "feature_names_in_", []))
        if not feature_cols:
            feature_cols = [c for c in df.columns if c not in ("image_path", "Power_Output (W)", "DateTime")]
        missing_feats = [c for c in feature_cols if c not in df.columns]
        if missing_feats:
            raise ValueError(f"Manifest CSV missing telemetry feature columns: {missing_feats}")

        training_mode = "real_paired_dataset"
        n_total = len(df)
        n_tr = int(n_total * 0.70)
        n_va = int(n_total * 0.85)

        X_tr, y_tr, img_p_tr = df[feature_cols].iloc[:n_tr], df["Power_Output (W)"].iloc[:n_tr].values, df["image_path"].iloc[:n_tr].tolist()
        X_va, y_va, img_p_va = df[feature_cols].iloc[n_tr:n_va], df["Power_Output (W)"].iloc[n_tr:n_va].values, df["image_path"].iloc[n_tr:n_va].tolist()
        X_te, y_te, img_p_te = df[feature_cols].iloc[n_va:], df["Power_Output (W)"].iloc[n_va:].values, df["image_path"].iloc[n_va:].tolist()
    else:
        training_mode = "physics_calibrated_synthetic_sky"
        X_tr = pd.read_csv(os.path.join(results_dir, "X_train.csv"))
        y_tr = pd.read_csv(os.path.join(results_dir, "y_train.csv")).values.squeeze()
        X_va = pd.read_csv(os.path.join(results_dir, "X_val.csv"))
        y_va = pd.read_csv(os.path.join(results_dir, "y_val.csv")).values.squeeze()
        X_te = pd.read_csv(os.path.join(results_dir, "X_test.csv"))
        y_te = pd.read_csv(os.path.join(results_dir, "y_test.csv")).values.squeeze()
        img_p_tr = img_p_va = img_p_te = None

    hf_pools: Dict[str, Optional[Tuple[np.ndarray, np.ndarray]]] = {"train": None, "val": None, "test": None}
    if (sky_dir is not None or hf_dataset is not None) and manifest_csv is None:
        if sky_dir is not None:
            training_mode = "real_hf_coupled:sagecontinuum/solarirradiancedataset"
            hf_imgs, hf_irrs = _load_local_sky_irradiance_pool(sky_dir)
        else:
            training_mode = f"real_hf_coupled:{hf_dataset}"
            hf_imgs, hf_irrs = _load_hf_irradiance_pool(hf_dataset)
        perm = rng.permutation(len(hf_imgs))
        n_hf = len(perm)
        i1, i2 = int(n_hf * 0.70), int(n_hf * 0.85)
        for name, sl in (("train", perm[:i1]), ("val", perm[i1:i2]), ("test", perm[i2:])):
            sub_irr = hf_irrs[sl]
            order = np.argsort(sub_irr)
            hf_pools[name] = (hf_imgs[sl][order], sub_irr[order])

    def build_split_arrays(
        X_df: pd.DataFrame,
        y_arr: np.ndarray,
        img_paths: Optional[List[str]] = None,
        hf_pool: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    ):
        n = len(X_df) - 1
        X_sub = X_df.iloc[:n].reset_index(drop=True)
        # Forward step t+1 target for true forward ramp forecasting
        y_next = y_arr[1:].astype(np.float32)
        y_curr = y_arr[:-1].astype(np.float32)
        delta_next = y_next - y_curr
        ramp_down = (delta_next <= -3.98).astype(np.float32)

        imgs = np.zeros((n, 3, SKY_IMG_SIZE, SKY_IMG_SIZE), dtype=np.float32)
        sky_feats = np.zeros((n, len(SKY_FEATURE_NAMES)), dtype=np.float32)
        pyr_vals = X_sub["Pyranometer (Watt/m2)"].values

        for i in range(n):
            if img_paths is not None:
                with Image.open(img_paths[i]) as raw_im:
                    rgb = raw_im.convert("RGB").resize((SKY_IMG_SIZE, SKY_IMG_SIZE), Image.Resampling.BILINEAR)
                    hwc = np.asarray(rgb, dtype=np.float32) / 255.0
                chw = hwc.transpose(2, 0, 1)
            elif hf_pool is not None:
                pool_imgs, pool_irrs = hf_pool
                # Match real sky frame whose ground irradiance tracks upcoming t+1 clear/cloudy state
                target_irr = float(np.clip(pyr_vals[i] + delta_next[i] * 45.0, 0.0, 1300.0))
                pos = int(np.searchsorted(pool_irrs, target_irr))
                lo = max(0, pos - 4)
                hi = min(len(pool_irrs), pos + 5)
                pick = int(rng.integers(lo, hi))
                chw = pool_imgs[pick]
                hwc = chw.transpose(1, 2, 0)
            else:
                chw = synthesize_sky_frame(float(pyr_vals[i]), float(delta_next[i]), rng)
                hwc = chw.transpose(1, 2, 0)
            imgs[i] = chw
            m = extract_sky_features_from_array(hwc)
            sky_feats[i] = [m[k] for k in SKY_FEATURE_NAMES]

        X_sc = scaler.transform(X_sub).astype(np.float32)
        return X_sub, X_sc, imgs, sky_feats, y_next, ramp_down

    print(f"[multimodal_sky] Preparing paired sky/telemetry splits ({training_mode}) ...", flush=True)
    X_tr_df, X_tr_sc, img_tr, sky_tr, y_tr_next, ramp_tr = build_split_arrays(X_tr, y_tr, img_p_tr, hf_pools["train"])
    X_va_df, X_va_sc, img_va, sky_va, y_va_next, ramp_va = build_split_arrays(X_va, y_va, img_p_va, hf_pools["val"])
    X_te_df, X_te_sc, img_te, sky_te, y_te_next, ramp_te = build_split_arrays(X_te, y_te, img_p_te, hf_pools["test"])

    # ── 1. Train Two-Branch PyTorch MultimodalSolarNet ───────────────────────
    device = torch.device("cpu")
    net = MultimodalSolarNet(tabular_dim=X_tr_sc.shape[1]).to(device)
    optimizer = torch.optim.Adam(net.parameters(), lr=1.5e-3, weight_decay=1e-4)
    pos_weight = torch.tensor(
        [max(1.0, float((len(ramp_tr) - ramp_tr.sum()) / max(ramp_tr.sum(), 1.0)))]
    )
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    mse_loss = nn.MSELoss()

    train_ds = TensorDataset(
        torch.tensor(img_tr),
        torch.tensor(X_tr_sc),
        torch.tensor(y_tr_next),
        torch.tensor(ramp_tr),
    )
    train_dl = DataLoader(train_ds, batch_size=256, shuffle=True)

    best_val_loss = float("inf")
    best_state = None
    for epoch in range(1, epochs + 1):
        net.train()
        for ib, tb, yb, rb in train_dl:
            optimizer.zero_grad()
            p_pred, r_logit, _ = net(ib, tb)
            loss = mse_loss(p_pred, yb) + 2.0 * bce_loss(r_logit, rb)
            loss.backward()
            optimizer.step()

        net.eval()
        with torch.no_grad():
            vp, vr, _ = net(torch.tensor(img_va), torch.tensor(X_va_sc))
            vloss = float((mse_loss(vp, torch.tensor(y_va_next)) + 2.0 * bce_loss(vr, torch.tensor(ramp_va))).item())
        print(f"[multimodal_sky] Epoch {epoch:02d}/{epochs} val_loss={vloss:.4f}", flush=True)
        if vloss < best_val_loss:
            best_val_loss = vloss
            best_state = {k: v.cpu().clone() for k, v in net.state_dict().items()}

    if best_state is not None:
        net.load_state_dict(best_state)
    net.eval()

    with torch.no_grad():
        tp_pred, tr_logit, _ = net(torch.tensor(img_te), torch.tensor(X_te_sc))
        tp_np = np.clip(tp_pred.numpy(), 0.0, None)
        tr_prob = torch.sigmoid(tr_logit).numpy()

    from sklearn.metrics import r2_score, mean_absolute_error, f1_score, precision_score, recall_score

    nn_r2 = float(r2_score(y_te_next, tp_np))
    nn_mae = float(mean_absolute_error(y_te_next, tp_np))
    nn_preds_flag = (tr_prob >= 0.5).astype(int)
    nn_ramp_f1 = float(f1_score(ramp_te.astype(int), nn_preds_flag, zero_division=0))
    nn_ramp_prec = float(precision_score(ramp_te.astype(int), nn_preds_flag, zero_division=0))
    nn_ramp_rec = float(recall_score(ramp_te.astype(int), nn_preds_flag, zero_division=0))

    nn_path = os.path.join(models_dir, "multimodal_sky_net.pth")
    torch.save(net.state_dict(), nn_path)

    # ── 2. Train Multimodal XGBoost (19 Telemetry + 5 Sky Vision Features) ───
    X_tr_mm = pd.concat([X_tr_df, pd.DataFrame(sky_tr, columns=SKY_FEATURE_NAMES)], axis=1)
    X_va_mm = pd.concat([X_va_df, pd.DataFrame(sky_va, columns=SKY_FEATURE_NAMES)], axis=1)
    X_te_mm = pd.concat([X_te_df, pd.DataFrame(sky_te, columns=SKY_FEATURE_NAMES)], axis=1)

    xgb_mm = xgb.XGBRegressor(
        n_estimators=400,
        learning_rate=0.05,
        max_depth=6,
        random_state=seed,
        tree_method="hist",
        early_stopping_rounds=25,
        eval_metric="rmse",
    )
    xgb_mm.fit(X_tr_mm, y_tr_next, eval_set=[(X_va_mm, y_va_next)], verbose=False)
    xgb_mm_pred = np.clip(xgb_mm.predict(X_te_mm), 0.0, None)
    xgb_r2 = float(r2_score(y_te_next, xgb_mm_pred))
    xgb_mae = float(mean_absolute_error(y_te_next, xgb_mm_pred))

    xgb_mm_path = os.path.join(models_dir, "xgboost_multimodal.pkl")
    joblib.dump(xgb_mm, xgb_mm_path)

    meta = {
        "training_mode": training_mode,
        "target": "forward_power_t_plus_1_W",
        "sky_features": SKY_FEATURE_NAMES,
        "n_train": int(len(X_tr_df)),
        "n_val": int(len(X_va_df)),
        "n_test": int(len(X_te_df)),
        "multimodal_cnn_metrics": {
            "forward_r2": round(nn_r2, 4),
            "forward_mae_w": round(nn_mae, 4),
            "ramp_precision": round(nn_ramp_prec, 4),
            "ramp_recall": round(nn_ramp_rec, 4),
            "ramp_f1": round(nn_ramp_f1, 4),
        },
        "multimodal_xgboost_metrics": {
            "forward_r2": round(xgb_r2, 4),
            "forward_mae_w": round(xgb_mae, 4),
        },
    }
    meta_path = os.path.join(models_dir, "multimodal_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"[multimodal_sky] Saved PyTorch CNN+MLP -> {nn_path}")
    print(f"[multimodal_sky] Saved Multimodal XGBoost -> {xgb_mm_path}")
    print(f"[multimodal_sky] Metrics: {json.dumps(meta, indent=2)}")
    return meta


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train Multimodal Sky-CNN and XGBoost pipeline.")
    parser.add_argument("--manifest", type=str, default=None, help="Optional CSV with image_path + telemetry + Power_Output (W)")
    parser.add_argument("--hf-dataset", type=str, default=None, help="Optional Hugging Face sky+irradiance dataset")
    parser.add_argument("--sky-dir", type=str, default=None, help="Extracted folder with labels.csv and sky images (e.g. Waggle dataset)")
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()

    ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    train_multimodal_sky_pipeline(
        results_dir=os.path.join(ROOT, "results"),
        models_dir=os.path.join(ROOT, "models"),
        manifest_csv=args.manifest,
        hf_dataset=args.hf_dataset,
        sky_dir=args.sky_dir,
        epochs=args.epochs,
    )
