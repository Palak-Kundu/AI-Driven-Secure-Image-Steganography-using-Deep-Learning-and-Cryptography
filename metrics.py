"""
metrics.py
All evaluation metrics for the steganography system.

Image Quality   : PSNR, SSIM
Security        : BER (Bit Error Rate), Steganalysis Detection Accuracy
Capacity        : Bits-per-pixel (bpp)
"""

import numpy as np
from skimage.metrics import structural_similarity as ssim_func
from typing import Tuple


# ══════════════════════════════════════════════════════════════
#  IMAGE QUALITY
# ══════════════════════════════════════════════════════════════

def compute_psnr(original: np.ndarray, stego: np.ndarray) -> float:
    """
    Peak Signal-to-Noise Ratio (dB).

    Higher is better.  Typical targets:
        > 40 dB  →  excellent  (imperceptible difference)
        35–40 dB →  good
        < 35 dB  →  noticeable

    Both arrays should be uint8 (0-255) with the same shape (H, W, 3).
    """
    original = original.astype(np.float64)
    stego    = stego.astype(np.float64)
    mse      = np.mean((original - stego) ** 2)
    if mse == 0:
        return float("inf")
    return 20.0 * np.log10(255.0 / np.sqrt(mse))


def compute_ssim(original: np.ndarray, stego: np.ndarray) -> float:
    """
    Structural Similarity Index Measure [0, 1].

    Higher is better.  Typical targets:
        > 0.98  →  excellent
        0.95–0.98 →  good
        < 0.95  →  potentially detectable

    Expects uint8 arrays of shape (H, W, 3).
    """
    return ssim_func(
        original,
        stego,
        multichannel=True,
        channel_axis=2,
        data_range=255,
    )


def image_quality_report(original: np.ndarray, stego: np.ndarray) -> dict:
    """Return a dict with both PSNR and SSIM plus pass/fail judgements."""
    psnr = compute_psnr(original, stego)
    ssim = compute_ssim(original, stego)
    return {
        "PSNR_dB":        round(psnr, 4),
        "SSIM":           round(ssim, 6),
        "PSNR_pass":      psnr > 40.0,
        "SSIM_pass":      ssim > 0.98,
    }


# ══════════════════════════════════════════════════════════════
#  SECURITY  ─  BER & Steganalysis
# ══════════════════════════════════════════════════════════════

def compute_ber(
    original_bits: np.ndarray,
    recovered_bits: np.ndarray,
) -> float:
    """
    Bit Error Rate  =  errors / total_bits.

    Lower is better.  Target: BER < 0.01 (< 1 % error rate).
    Both arrays should be binary uint8 of the same length.
    Recovered bits are first binarised with a 0.5 threshold if they are floats.
    """
    if recovered_bits.dtype == np.float32 or recovered_bits.dtype == np.float64:
        recovered_bits = (recovered_bits >= 0.5).astype(np.uint8)

    n = min(len(original_bits), len(recovered_bits))
    errors = np.sum(original_bits[:n] != recovered_bits[:n])
    return float(errors) / n


def compute_ber_report(original_bits: np.ndarray, recovered_bits: np.ndarray) -> dict:
    ber = compute_ber(original_bits, recovered_bits)
    return {
        "BER":          round(ber, 6),
        "BER_percent":  round(ber * 100, 4),
        "BER_pass":     ber < 0.01,
        "total_bits":   min(len(original_bits), len(recovered_bits)),
        "error_bits":   int(round(ber * min(len(original_bits), len(recovered_bits)))),
    }


# ──────────────────── Steganalysis (RS Analysis) ─────────────────────

def _rs_analysis_single_channel(channel: np.ndarray) -> Tuple[float, float, float, float]:
    """
    RS (Regular-Singular) Steganalysis on one 8-bit channel.
    Returns (Rm, Sm, Rm_neg, Sm_neg).

    Reference: Fridrich et al., "Reliable Detection of LSB Steganography
    in Color and Grayscale Images."
    """
    H, W   = channel.shape
    f      = np.int32(channel)   # avoid overflow

    def discriminant(group):
        """Variability measure of a pixel group."""
        return np.sum(np.abs(np.diff(group.astype(np.int32))))

    def flip_F1(x):  # F1 mask: 0↔1
        lsb = x & 1
        return np.where(lsb == 0, x + 1, x - 1)

    def flip_F_neg1(x):  # F-1 mask: -1↔0 (in mod-256)
        lsb = x & 1
        return np.where(lsb == 0, np.clip(x - 1, 0, 255),
                        np.clip(x + 1, 0, 255))

    # Use non-overlapping 4-pixel horizontal groups
    groups  = f[:, : (W // 4) * 4].reshape(-1, 4)
    R, S, R_neg, S_neg = 0, 0, 0, 0
    count = len(groups)

    for g in groups:
        d      = discriminant(g)
        g_f1   = flip_F1(g)
        g_fn1  = flip_F_neg1(g)

        if discriminant(g_f1) > d:
            R += 1
        elif discriminant(g_f1) < d:
            S += 1

        if discriminant(g_fn1) > d:
            R_neg += 1
        elif discriminant(g_fn1) < d:
            S_neg += 1

    if count == 0:
        return 0.0, 0.0, 0.0, 0.0
    return R / count, S / count, R_neg / count, S_neg / count


def rs_steganalysis(image: np.ndarray) -> dict:
    """
    Run RS steganalysis on an RGB image and estimate the hidden message rate.

    Returns:
        estimated_rate   : estimated fraction of pixels that carry hidden data (0–1)
        detection_score  : heuristic [0–1]; > 0.5 suggests steganography present
        per_channel      : per-channel (R, G, B) RS values
    """
    results = {}
    rates   = []

    for i, ch_name in enumerate(["R", "G", "B"]):
        ch = image[:, :, i]
        Rm, Sm, Rm_neg, Sm_neg = _rs_analysis_single_channel(ch)

        # Estimate message rate p from:  Rm - Sm  ≈  Rm_neg - Sm_neg  when p≠0
        denominator = 2 * (Rm + Sm - Rm_neg - Sm_neg)
        if abs(denominator) > 1e-6:
            p = (Rm_neg - Rm + Sm - Sm_neg) / denominator
        else:
            p = 0.0

        p = float(np.clip(p, 0, 1))
        results[ch_name] = {"Rm": Rm, "Sm": Sm, "Rm_neg": Rm_neg, "Sm_neg": Sm_neg, "estimated_rate": p}
        rates.append(p)

    avg_rate     = float(np.mean(rates))
    # Detection score: how asymmetric is Rm vs Rm_neg (classic RS signature)
    asym         = float(np.mean([abs(results[c]["Rm"] - results[c]["Rm_neg"]) for c in ["R","G","B"]]))
    det_score    = float(np.clip(asym * 5 + avg_rate, 0, 1))   # rough heuristic

    return {
        "estimated_hidden_rate": round(avg_rate, 4),
        "detection_score":       round(det_score, 4),
        "detected":              det_score > 0.5,
        "per_channel":           results,
    }


def chi_square_steganalysis(image: np.ndarray) -> dict:
    """
    Chi-square attack: tests whether LSB-pair histograms are unusually uniform.
    A high p_value (> 0.05) suggests LSB embedding is present.

    Works best against naive LSB replacement; our CNN should evade this.
    """
    from scipy.stats import chi2

    chi2_vals, p_values = [], []
    for i in range(3):
        ch    = image[:, :, i].flatten().astype(np.int32)
        # Pair up even/odd value counts
        hist  = np.bincount(ch, minlength=256)
        # Chi-square on pairs (0,1), (2,3), ..., (254,255)
        expected = [(hist[2*k] + hist[2*k + 1]) / 2 for k in range(128)]
        observed = [hist[2*k] for k in range(128)]
        obs, exp = np.array(observed), np.array(expected)
        # Only keep bins with expected > 0
        mask  = exp > 0
        chi2v = np.sum((obs[mask] - exp[mask]) ** 2 / exp[mask])
        dof   = np.sum(mask) - 1
        pval  = 1 - chi2.cdf(chi2v, dof) if dof > 0 else 1.0
        chi2_vals.append(chi2v)
        p_values.append(pval)

    avg_pval = float(np.mean(p_values))
    return {
        "chi2_values":  [round(v, 4) for v in chi2_vals],
        "p_values":     [round(p, 6) for p in p_values],
        "avg_p_value":  round(avg_pval, 6),
        "lsb_detected": avg_pval > 0.05,
    }


def steganalysis_report(cover: np.ndarray, stego: np.ndarray) -> dict:
    """
    Run both steganalysis methods on cover and stego images.
    Goal: stego should be as hard to detect as the cover.
    """
    return {
        "cover_rs":       rs_steganalysis(cover),
        "stego_rs":       rs_steganalysis(stego),
        "cover_chi2":     chi_square_steganalysis(cover),
        "stego_chi2":     chi_square_steganalysis(stego),
    }


# ══════════════════════════════════════════════════════════════
#  CAPACITY  ─  Bits per Pixel
# ══════════════════════════════════════════════════════════════

def compute_bpp(num_hidden_bits: int, image: np.ndarray) -> float:
    """
    Bits per pixel = hidden bits / (H × W).
    Standard naive LSB = 3.0 bpp (1 bit per channel).
    Our CNN can target ~1.0 bpp while maintaining high PSNR.
    """
    H, W, _ = image.shape
    return float(num_hidden_bits) / (H * W)


def capacity_report(num_hidden_bits: int, image: np.ndarray) -> dict:
    bpp = compute_bpp(num_hidden_bits, image)
    H, W, _ = image.shape
    return {
        "bpp":             round(bpp, 4),
        "hidden_bits":     num_hidden_bits,
        "image_pixels":    H * W,
        "max_bpp_naive":   3.0,
        "capacity_ratio":  round(bpp / 3.0, 4),
    }


# ══════════════════════════════════════════════════════════════
#  SUMMARY REPORT
# ══════════════════════════════════════════════════════════════

def full_metrics_report(
    cover:          np.ndarray,
    stego:          np.ndarray,
    original_bits:  np.ndarray,
    recovered_bits: np.ndarray,
) -> dict:
    """Convenience wrapper – runs all metrics and returns a single dict."""
    return {
        "image_quality":  image_quality_report(cover, stego),
        "bit_recovery":   compute_ber_report(original_bits, recovered_bits),
        "capacity":       capacity_report(len(original_bits), cover),
        "steganalysis":   steganalysis_report(cover, stego),
    }
