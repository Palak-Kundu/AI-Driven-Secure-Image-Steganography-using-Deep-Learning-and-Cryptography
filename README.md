# AI-Driven Secure Image Steganography
### CNN Autoencoder + AES/RSA + Robustness Analysis

---

## Overview

This project implements an end-to-end secure image steganography system
that hides encrypted text messages inside cover images using a trained
CNN autoencoder, and analyses the result across four dimensions:
image quality, security, capacity, and robustness.

```
Text Message
    │
    ▼
┌────────────────────────────┐
│  AES-256-CBC Encryption    │  ← random key per message
└────────────┬───────────────┘
             │ ciphertext + IV
             ▼
┌────────────────────────────┐
│  RSA-2048 Key Wrapping     │  ← encrypts AES key with receiver's pub key
└────────────┬───────────────┘
             │ cipher bundle
             ▼
┌────────────────────────────┐
│  Bit-stream Serialisation  │  ← JSON → UTF-8 → binary array
└────────────┬───────────────┘
             │ bitstream (N bits)
             ▼
┌────────────────────────────────────────────┐
│  CNN Encoder (PrepNet + StegoEncoder)      │  ← cover image + bitstream → stego image
└────────────────────────────────────────────┘
             │ stego image (visually identical to cover)
             ▼
          [transmit over channel]
             │
             ▼
┌────────────────────────────────────────────┐
│  CNN Decoder (StegoDecoder)               │  ← stego image → bit probabilities
└────────────────────────────────────────────┘
             │
             ▼
┌────────────────────────────┐
│  RSA Key Unwrap            │  ← receiver's private key
└────────────┬───────────────┘
             │ AES key
             ▼
┌────────────────────────────┐
│  AES-256-CBC Decryption    │
└────────────┬───────────────┘
             │
             ▼
       Original Message
```

---

## File Structure

```
stego_project/
├── crypto_utils.py      # AES-256 + RSA-2048 encryption/decryption + bit-stream helpers
├── model.py             # CNN autoencoder: PrepNet + StegoEncoder + StegoDecoder + Loss
├── metrics.py           # PSNR, SSIM, BER, bpp, RS steganalysis, Chi-square attack
├── robustness.py        # JPEG compression, Gaussian noise, cropping + STE-JPEG
├── train.py             # Training loop with checkpointing and JPEG augmentation
├── pipeline.py          # End-to-end encode / decode demo with full metrics report
└── requirements.txt
```

---

## Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the model
```bash
python train.py \
    --data_dir /path/to/cover/images \
    --epochs 100 \
    --batch_size 8 \
    --msg_bits 1024 \
    --lambda_img 1.0 \
    --lambda_bit 1.0 \
    --jpeg_aug            # enable JPEG robustness training
```

Training tips:
- Use DIV2K, COCO, or ImageNet as cover image datasets (≥ 1000 images).
- Start with `--lambda_img 1.0 --lambda_bit 1.0`; after 20 epochs, increase `--lambda_bit` to 2.0 for better bit recovery.
- `--jpeg_aug` injects differentiable JPEG into training (STE), greatly improving robustness to JPEG compression at test time.

### 3. Run the encode/decode demo
```bash
python pipeline.py \
    --cover    /path/to/cover.png \
    --message  "Top secret payload" \
    --ckpt     checkpoints/best_model.pth \
    --out_dir  output/
```

The demo prints a full evaluation table and saves `output/stego.png` and `output/metrics_report.json`.

---

## Architecture Details

### CNN Model (`model.py`)

| Module        | Role                                      | Params (~) |
|---------------|-------------------------------------------|------------|
| PrepNet       | Converts 1-ch secret map → 3-ch features | 50K        |
| StegoEncoder  | Hides prepared secret in cover (6→3 ch)   | 300K       |
| StegoDecoder  | Extracts bits from stego (3→1 ch logits)  | 300K       |

**Loss function:**
```
L = λ_img × MSE(stego, cover)  +  λ_bit × BCE(bit_logits, target_bits)
```

### Cryptography (`crypto_utils.py`)

| Layer     | Algorithm      | Key Size | Purpose                          |
|-----------|---------------|----------|----------------------------------|
| Symmetric | AES-256-CBC   | 256-bit  | Encrypts the secret message      |
| Asymmetric| RSA-OAEP      | 2048-bit | Wraps and protects the AES key   |

The bitstream embedded in the image contains only `{ciphertext, iv}`.
The AES key travels separately, RSA-encrypted — so even if the stego image is detected,
the message remains cryptographically protected.

---

## Metrics

### Image Quality (higher = better)
| Metric | Target    | Description                                         |
|--------|-----------|-----------------------------------------------------|
| PSNR   | > 40 dB   | Signal-to-noise ratio between cover and stego       |
| SSIM   | > 0.98    | Structural similarity (luminance, contrast, structure)|

### Security (lower BER = better)
| Metric                | Target   | Description                                    |
|-----------------------|----------|------------------------------------------------|
| BER                   | < 1 %    | Fraction of incorrectly recovered bits         |
| RS steganalysis score | < 0.5    | RS regularities that reveal LSB embedding      |
| Chi-square p-value    | < 0.05   | LSB pair histogram uniformity test             |

### Capacity
| Metric | Typical Range | Description                      |
|--------|---------------|----------------------------------|
| bpp    | 0.1 – 1.0     | Hidden bits per image pixel      |

### Robustness (BER after attack)
| Attack              | Levels tested              | Target BER |
|---------------------|----------------------------|------------|
| JPEG compression    | Q=90, 70, 50, 30           | < 1% at Q≥70 |
| Gaussian noise      | σ=5, 10, 20, 30            | < 1% at σ≤10 |
| Cropping            | 5%, 10%, 20%, 30%          | < 5% at ≤10% |

---

## Design Choices & Trade-offs

### Why CNN autoencoder instead of LSB?
- LSB is trivially detected by RS and chi-square steganalysis.
- The CNN learns to spread perturbations across all frequency components, making statistical detection much harder.

### Why AES + RSA (hybrid encryption)?
- AES is fast for bulk data; RSA enables key exchange without a shared secret.
- Only the RSA-encrypted AES key needs to be transmitted out-of-band; the ciphertext travels inside the image.

### Why STE-JPEG training?
- Standard end-to-end training fails because JPEG quantisation is non-differentiable.
- Straight-Through Estimation lets gradients flow as if JPEG were identity, while the forward pass sees real compression artefacts. This is the standard technique used in HiDDeN (Zhu et al., 2018) and StegaStamp.

### Capacity vs Fidelity trade-off
- Larger `msg_bits` → lower bpp → less change per pixel → better PSNR/SSIM.
- If you increase `msg_bits` beyond H×W, the bitstream is tiled and PSNR may drop.
- Recommended: `msg_bits ≤ 0.25 × H × W` for good fidelity.

---

## References

1. Zhu, J. et al. (2018). **HiDDeN: Hiding Data With Deep Networks.** ECCV.
2. Tancik, M. et al. (2020). **StegaStamp: Invisible Hyperlinks in Physical Photographs.** CVPR.
3. Fridrich, J. et al. (2001). **Reliable Detection of LSB Steganography in Color and Grayscale Images.** MM&Sec.
4. Baluja, S. (2017). **Hiding Images in Plain Sight: Deep Steganography.** NeurIPS.
