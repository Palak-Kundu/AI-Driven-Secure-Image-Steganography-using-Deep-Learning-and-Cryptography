"""
robustness.py
Attack simulation for robustness evaluation.

Attacks tested:
    1. JPEG Compression  – quality Q ∈ {90, 70, 50, 30}
    2. Gaussian Noise    – σ ∈ {5, 10, 20, 30}
    3. Cropping          – crop fractions ∈ {5%, 10%, 20%, 30%}

Each attack returns a degraded stego image (uint8).
The caller feeds it through the decoder to measure post-attack BER.
"""

import io
import numpy as np
from PIL import Image


# ══════════════════════════════════════════════════════════════
#  JPEG Compression
# ══════════════════════════════════════════════════════════════

def attack_jpeg(stego: np.ndarray, quality: int = 70) -> np.ndarray:
    """
    Simulate JPEG compression / re-save at the given quality (1–95).
    Returns a uint8 numpy array of the same spatial size.
    """
    assert 1 <= quality <= 95, "JPEG quality must be in [1, 95]"
    img    = Image.fromarray(stego.astype(np.uint8))
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    return np.array(Image.open(buffer).convert("RGB"))


def jpeg_sweep(stego: np.ndarray, qualities=(90, 70, 50, 30)):
    """Return a list of (quality, attacked_image) tuples."""
    return [(q, attack_jpeg(stego, q)) for q in qualities]


# ══════════════════════════════════════════════════════════════
#  Gaussian Noise
# ══════════════════════════════════════════════════════════════

def attack_gaussian_noise(stego: np.ndarray, sigma: float = 10.0, seed: int = 42) -> np.ndarray:
    """
    Add zero-mean Gaussian noise with std = sigma (in pixel intensity units).
    Clips the result to [0, 255].
    """
    rng   = np.random.default_rng(seed)
    noise = rng.normal(0, sigma, stego.shape)
    noisy = np.clip(stego.astype(np.float32) + noise, 0, 255)
    return noisy.astype(np.uint8)


def gaussian_sweep(stego: np.ndarray, sigmas=(5, 10, 20, 30)):
    """Return a list of (sigma, attacked_image) tuples."""
    return [(s, attack_gaussian_noise(stego, s)) for s in sigmas]


# ══════════════════════════════════════════════════════════════
#  Cropping
# ══════════════════════════════════════════════════════════════

def attack_crop(stego: np.ndarray, fraction: float = 0.1, position: str = "center") -> np.ndarray:
    """
    Crop a rectangle of size (fraction * H) × (fraction * W) and fill with
    the mean pixel value (simulating data loss).

    position : 'center' | 'topleft' | 'random'
    Returns  : uint8 array – same shape as input (cropped region zeroed/filled)
    """
    assert 0 < fraction < 1, "fraction must be in (0, 1)"
    H, W, C = stego.shape
    h_crop  = max(1, int(fraction * H))
    w_crop  = max(1, int(fraction * W))
    result  = stego.copy()
    fill    = int(np.mean(stego))

    if position == "center":
        y0 = (H - h_crop) // 2
        x0 = (W - w_crop) // 2
    elif position == "topleft":
        y0, x0 = 0, 0
    elif position == "random":
        rng = np.random.default_rng(0)
        y0  = int(rng.integers(0, H - h_crop + 1))
        x0  = int(rng.integers(0, W - w_crop + 1))
    else:
        raise ValueError(f"Unknown position: {position}")

    result[y0: y0 + h_crop, x0: x0 + w_crop, :] = fill
    return result


def crop_sweep(stego: np.ndarray, fractions=(0.05, 0.10, 0.20, 0.30)):
    """Return a list of (fraction, attacked_image) tuples."""
    return [(f, attack_crop(stego, f)) for f in fractions]


# ══════════════════════════════════════════════════════════════
#  Combined Robustness Evaluator
# ══════════════════════════════════════════════════════════════

def run_robustness_suite(
    stego_np:       np.ndarray,     # H×W×3 uint8
    original_bits:  np.ndarray,     # 1-D binary uint8
    decode_fn,                       # callable: np.ndarray → np.ndarray (recovered float bits)
    jpeg_qualities=(90, 70, 50, 30),
    noise_sigmas=(5, 10, 20, 30),
    crop_fractions=(0.05, 0.10, 0.20, 0.30),
) -> dict:
    """
    Run all three attack sweeps, decode after each attack, and report BER.

    decode_fn signature:
        attacked_image (uint8 numpy) → recovered_bit_probs (float32 numpy 1-D)
    """
    from metrics import compute_ber, compute_psnr

    def _eval(attacked: np.ndarray, label: str) -> dict:
        recovered = decode_fn(attacked)
        ber       = compute_ber(original_bits, recovered)
        psnr      = compute_psnr(stego_np, attacked)
        return {"label": label, "BER": round(ber, 6), "PSNR_dB": round(psnr, 4)}

    results = {"jpeg": [], "gaussian": [], "crop": []}

    for q, img in jpeg_sweep(stego_np, jpeg_qualities):
        results["jpeg"].append(_eval(img, f"JPEG_Q{q}"))

    for s, img in gaussian_sweep(stego_np, noise_sigmas):
        results["gaussian"].append(_eval(img, f"GaussianNoise_σ{s}"))

    for f, img in crop_sweep(stego_np, crop_fractions):
        results["crop"].append(_eval(img, f"Crop_{int(f*100)}pct"))

    return results


# ══════════════════════════════════════════════════════════════
#  Differentiable JPEG (for training-time robustness)
# ══════════════════════════════════════════════════════════════
# Optionally inject a non-differentiable JPEG step during training
# by using straight-through estimation (STE):
#   stego_attacked = stego + (jpeg(stego) - stego).detach()
# This lets gradients flow through the encoder/decoder while the
# JPEG degradation acts as a data-augmentation bottleneck.

def differentiable_jpeg_ste(stego_tensor, quality: int = 70):
    """
    Straight-through estimator for JPEG compression.
    Works on a (B, 3, H, W) float32 torch tensor in [0, 1].
    Returns a tensor of the same shape with JPEG artefacts but passable gradients.
    """
    import torch

    B = stego_tensor.shape[0]
    attacked_list = []

    for i in range(B):
        img_np = (stego_tensor[i].detach().permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
        attacked = attack_jpeg(img_np, quality)
        attacked_t = torch.from_numpy(attacked.astype(np.float32) / 255.0).permute(2, 0, 1)
        attacked_list.append(attacked_t)

    attacked_batch = torch.stack(attacked_list).to(stego_tensor.device)
    # STE: forward uses JPEG output; backward treats as identity
    return stego_tensor + (attacked_batch - stego_tensor).detach()
