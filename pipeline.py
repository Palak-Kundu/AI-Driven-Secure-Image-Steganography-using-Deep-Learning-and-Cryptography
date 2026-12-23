"""
pipeline.py
End-to-end encode / decode pipeline.

    Sender side
    ───────────
    1. Load cover image
    2. Encrypt message  →  AES ciphertext
    3. RSA-wrap AES key
    4. Serialise cipher bundle  →  bitstream
    5. CNN-encode (hide bitstream in cover)  →  stego image
    6. Save stego image + encrypted_key

    Receiver side
    ─────────────
    1. Load stego image
    2. CNN-decode  →  recovered bit probabilities
    3. Binarise  →  bitstream
    4. Deserialise bitstream  →  cipher bundle
    5. RSA-unwrap AES key with private key
    6. AES-decrypt  →  original message
"""

import os
import json
import numpy as np
import torch
from PIL import Image

from crypto_utils import (
    generate_rsa_keypair,
    full_encrypt,
    full_decrypt,
)
from model import StegoAutoencoder, numpy_to_tensor, tensor_to_numpy, bits_to_tensor
from metrics import full_metrics_report
from robustness import run_robustness_suite


# ═══════════════════════════════════════════════════════════════
#  Helpers
# ═══════════════════════════════════════════════════════════════

def load_image(path: str) -> np.ndarray:
    """Load an image as HxWx3 uint8 numpy array."""
    return np.array(Image.open(path).convert("RGB"))


def save_image(img: np.ndarray, path: str):
    """Save HxWx3 uint8 numpy array as PNG (lossless)."""
    Image.fromarray(img.astype(np.uint8)).save(path)


def load_model(ckpt_path: str, device="cpu") -> StegoAutoencoder:
    model = StegoAutoencoder()
    ckpt  = torch.load(ckpt_path, map_location=device)
    state = ckpt.get("model_state_dict", ckpt)
    model.load_state_dict(state)
    model.eval()
    return model.to(device)


def average_copies(probs: np.ndarray, num_bits: int) -> np.ndarray:
    """The message is tiled over the whole image: average every copy of each bit."""
    idx    = np.arange(probs.size) % num_bits
    sums   = np.bincount(idx, weights=probs, minlength=num_bits)
    counts = np.bincount(idx, minlength=num_bits)
    return (sums / counts).astype(np.float32)


# ═══════════════════════════════════════════════════════════════
#  Sender
# ═══════════════════════════════════════════════════════════════

def encode(
    message:     str,
    cover_path:  str,
    stego_path:  str,
    public_key,
    model:       StegoAutoencoder,
    device:      str = "cpu",
    msg_bits:    int = 1024,
) -> dict:
    """
    Encode a secret message into a cover image.

    Returns a transmission bundle dict containing the encrypted AES key
    (must be sent alongside the stego image to the receiver).
    """
    # ── 1. Encrypt the message ──────────────────────────────────────
    crypto_bundle = full_encrypt(message, public_key)
    bitstream     = crypto_bundle["bitstream"]      # binary uint8 1-D array
    encrypted_key = crypto_bundle["encrypted_key"]  # base64 string

    # Truncate / pad bitstream to fixed model capacity
    if len(bitstream) > msg_bits:
        raise ValueError(f"Message too long: needs {len(bitstream)} bits, capacity is {msg_bits}.")
    elif len(bitstream) < msg_bits:
        bitstream = np.pad(bitstream, (0, msg_bits - len(bitstream)))

    # ── 2. Load cover image ─────────────────────────────────────────
    cover_np  = load_image(cover_path)
    cover_t   = numpy_to_tensor(cover_np, device)
    bits_t    = bits_to_tensor(bitstream, device)

    # ── 3. CNN encode ───────────────────────────────────────────────
    with torch.no_grad():
        stego_t = model.encode_only(cover_t, bits_t)

    stego_np  = tensor_to_numpy(stego_t)

    # ── 4. Save stego image ─────────────────────────────────────────
    save_image(stego_np, stego_path)
    print(f"[encode] Stego image saved → {stego_path}")

    # ── 5. Build transmission bundle ───────────────────────────────
    bundle = {
        "encrypted_key": encrypted_key,
        "num_bits":      int(len(bitstream)),
    }
    return bundle, cover_np, stego_np, bitstream


# ═══════════════════════════════════════════════════════════════
#  Receiver
# ═══════════════════════════════════════════════════════════════

def decode(
    stego_path:    str,
    bundle:        dict,
    private_key,
    model:         StegoAutoencoder,
    device:        str = "cpu",
) -> str:
    # ── 1. Load stego image ─────────────────────────────────────────
    stego_np = load_image(stego_path)
    stego_t  = numpy_to_tensor(stego_np, device)

    # ── 2. CNN decode  →  bit probabilities ─────────────────────────
    with torch.no_grad():
        bit_probs = model.decode_only(stego_t).squeeze(0).cpu().numpy()

    recovered_bits = (average_copies(bit_probs, bundle["num_bits"]) >= 0.5).astype(np.uint8)

    # ── 3. Decrypt (may fail if BER is too high) ────────────────────
    try:
        message = full_decrypt(recovered_bits, bundle["encrypted_key"], private_key)
    except Exception as e:
        message = None

    return message, recovered_bits


# ═══════════════════════════════════════════════════════════════
#  Full Demo
# ═══════════════════════════════════════════════════════════════

def demo(
    cover_path: str,
    message:    str = "Secret payload!",
    ckpt_path:  str = "checkpoints/best_model.pth",
    out_dir:    str = "output",
    msg_bits:   int = 1024,
    run_robustness: bool = True,
):
    """
    Run the complete encode → evaluate → decode pipeline.
    Saves the stego image and prints a full metrics report.
    """
    os.makedirs(out_dir, exist_ok=True)
    device     = "cuda" if torch.cuda.is_available() else "cpu"
    stego_path = os.path.join(out_dir, "stego.png")

    print("=" * 60)
    print("  AI-Driven Secure Image Steganography Demo")
    print("=" * 60)

    # ── Key generation ──────────────────────────────────────────────
    print("\n[1] Generating RSA-2048 key pair …")
    private_key, public_key = generate_rsa_keypair(2048)

    # ── Load model ──────────────────────────────────────────────────
    print(f"[2] Loading model from {ckpt_path} …")
    model = load_model(ckpt_path, device)

    # ── Encode ──────────────────────────────────────────────────────
    print(f"[3] Encoding message into cover image …")
    print(f"    Message : \"{message}\"")
    bundle, cover_np, stego_np, original_bits = encode(
        message, cover_path, stego_path, public_key, model, device, msg_bits
    )

# ── Metrics ─────────────────────────────────────────────────────
    print(f"\n[4] Computing metrics …")
    _, recovered_bits = decode(stego_path, bundle, private_key, model, device)
    report = full_metrics_report(cover_np, stego_np, original_bits, recovered_bits)

    print("\n── Image Quality ─────────────────────────────────────────")
    iq = report["image_quality"]
    print(f"   PSNR : {iq['PSNR_dB']} dB  {'✓' if iq['PSNR_pass'] else '✗'} (target > 40 dB)")
    print(f"   SSIM : {iq['SSIM']}        {'✓' if iq['SSIM_pass'] else '✗'} (target > 0.98)")

    print("\n── Bit Recovery ──────────────────────────────────────────")
    br = report["bit_recovery"]
    print(f"   BER  : {br['BER_percent']}%  {'✓' if br['BER_pass'] else '✗'} (target < 1%)")
    print(f"   Errors: {br['error_bits']} / {br['total_bits']} bits")

    print("\n── Capacity ──────────────────────────────────────────────")
    cap = report["capacity"]
    print(f"   bpp   : {cap['bpp']} bits/pixel")
    print(f"   Ratio : {cap['capacity_ratio']} of naive LSB capacity")

    print("\n── Steganalysis ──────────────────────────────────────────")
    sa = report["steganalysis"]
    print(f"   RS detection score (cover) : {sa['cover_rs']['detection_score']}")
    print(f"   RS detection score (stego) : {sa['stego_rs']['detection_score']}")
    print(f"   Chi-sq avg p-value (stego) : {sa['stego_chi2']['avg_p_value']}")
    print(f"   LSB detected (Chi-sq)      : {sa['stego_chi2']['lsb_detected']}")

    # ── Robustness ──────────────────────────────────────────────────
    if run_robustness:
        print("\n[5] Running robustness attack suite …")

        def decode_fn(attacked_np):
            t = numpy_to_tensor(attacked_np, device)
            with torch.no_grad():
                probs = model.decode_only(t).squeeze(0).cpu().numpy()
            return average_copies(probs, len(original_bits))

        rob = run_robustness_suite(stego_np, original_bits, decode_fn)

        print("\n── JPEG Compression ──────────────────────────────────────")
        for r in rob["jpeg"]:
            flag = "✓" if r["BER"] < 0.01 else "✗"
            print(f"   {r['label']:20s}  BER={r['BER']:.4f}  PSNR={r['PSNR_dB']:.2f}dB  {flag}")

        print("\n── Gaussian Noise ────────────────────────────────────────")
        for r in rob["gaussian"]:
            flag = "✓" if r["BER"] < 0.01 else "✗"
            print(f"   {r['label']:20s}  BER={r['BER']:.4f}  PSNR={r['PSNR_dB']:.2f}dB  {flag}")

        print("\n── Cropping ──────────────────────────────────────────────")
        for r in rob["crop"]:
            flag = "✓" if r["BER"] < 0.05 else "✗"
            print(f"   {r['label']:20s}  BER={r['BER']:.4f}  PSNR={r['PSNR_dB']:.2f}dB  {flag}")

        report["robustness"] = rob

    # ── Save full report ────────────────────────────────────────────
    report_path = os.path.join(out_dir, "metrics_report.json")
    def _make_serialisable(obj):
        if isinstance(obj, dict):
            return {k: _make_serialisable(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [_make_serialisable(i) for i in obj]
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.bool_):
            return bool(obj)
        else:
            return obj

    with open(report_path, "w") as f:
        json.dump(_make_serialisable(report), f, indent=2)
    print(f"\n[6] Full report saved → {report_path}")

# ── Decode and verify ───────────────────────────────────────────
    print("\n[7] Final decode verification …")
    recovered_message, _ = decode(stego_path, bundle, private_key, model, device)
    if recovered_message is not None:
        match = recovered_message == message
        print(f"   Original  : {message}")
        print(f"   Recovered : {recovered_message}")
        print(f"   Match     : {'✓ PASS' if match else '✗ FAIL'}")
    else:
        print("   ✗ Full decryption failed — BER too high.")
        print("   This is normal before sufficient training.")
        print("   BER must reach < 1% for message recovery to work.")
    print("=" * 60)

    return report


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--cover",    required=True,             help="Path to cover image")
    p.add_argument("--message",  default="Secret payload!", help="Message to hide")
    p.add_argument("--ckpt",     default="checkpoints/best_model.pth")
    p.add_argument("--out_dir",  default="output")
    p.add_argument("--msg_bits", type=int, default=1024)
    p.add_argument("--no_rob",   action="store_true",       help="Skip robustness tests")
    args = p.parse_args()

    demo(args.cover, args.message, args.ckpt, args.out_dir, args.msg_bits, not args.no_rob)
