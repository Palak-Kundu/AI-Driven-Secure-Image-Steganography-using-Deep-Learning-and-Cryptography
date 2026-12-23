"""
model.py
CNN Autoencoder for image steganography.

Architecture
────────────
Encoder  : Cover image  + secret bitstream  →  Stego image
           The bitstream is tiled into a single-channel "secret map" matching
           the spatial dimensions of the cover, then concatenated channel-wise.

Decoder  : Stego image  →  recovered bitstream (logits)

PrepNet  : Lightweight CNN that preprocesses the secret map before concatenation
           with the cover image (improves hiding fidelity).

Both Encoder and Decoder use residual blocks with batch-norm for stable training.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple


# ─────────────────────────── Building Blocks ───────────────────────

class ResBlock(nn.Module):
    """Standard residual block: Conv→BN→ReLU→Conv→BN + skip connection."""

    def __init__(self, channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x):
        return F.relu(x + self.block(x))


class ConvBnRelu(nn.Module):
    def __init__(self, in_ch, out_ch, kernel=3, stride=1, padding=1):
        super().__init__()
        self.seq = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, stride=stride, padding=padding, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.seq(x)


# ─────────────────────────── PrepNet ───────────────────────────────

class PrepNet(nn.Module):
    """
    Processes the 1-channel secret map into a 3-channel feature representation
    that is easy for the encoder to weave into the cover image.
    """

    def __init__(self, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            ConvBnRelu(1, hidden),
            ResBlock(hidden),
            ConvBnRelu(hidden, hidden),
            ResBlock(hidden),
            ConvBnRelu(hidden, 3),      # match cover channels
        )

    def forward(self, secret_map):
        return self.net(secret_map)


# ─────────────────────────── Encoder ───────────────────────────────
    """
    Hides the prepared secret into the cover image.
    Input  : cover (B, 3, H, W)  +  prep_secret (B, 3, H, W)
    Output : stego (B, 3, H, W)  – visually indistinguishable from cover
    """
class StegoEncoder(nn.Module):
    def __init__(self, hidden: int = 64, max_delta: float = 0.05):
        super().__init__()
        self.max_delta = max_delta
        self.enc = nn.Sequential(
            ConvBnRelu(6, hidden),
            ResBlock(hidden),
            ResBlock(hidden),
            ConvBnRelu(hidden, hidden),
            ResBlock(hidden),
            nn.Conv2d(hidden, 3, kernel_size=1),   # raw residual, no ReLU/Sigmoid
        )

    def forward(self, cover, prepared_secret):
        x = torch.cat([cover, prepared_secret], dim=1)
        delta = torch.tanh(self.enc(x)) * self.max_delta   # at most ~13/255 per pixel
        return torch.clamp(cover + delta, 0.0, 1.0)


# ─────────────────────────── Decoder ───────────────────────────────

class StegoDecoder(nn.Module):
    """
    Extracts the hidden bitstream from a stego image.
    Input  : stego (B, 3, H, W)
    Output : bit_logits (B, 1, H, W)   – raw logits; apply sigmoid + round for bits
    """

    def __init__(self, hidden: int = 64):
        super().__init__()
        self.dec = nn.Sequential(
            ConvBnRelu(3, hidden),
            ResBlock(hidden),
            ResBlock(hidden),
            ConvBnRelu(hidden, hidden),
            ResBlock(hidden),
            nn.Conv2d(hidden, 1, kernel_size=1),   # 1-channel bit map
        )

    def forward(self, stego):
        return self.dec(stego)


# ─────────────────────────── Full Autoencoder ──────────────────────

class StegoAutoencoder(nn.Module):
    """
    Wraps PrepNet + Encoder + Decoder into a single trainable module.

    Forward:
        cover       : (B, 3, H, W)  float32 in [0, 1]
        secret_bits : (B, N)        float32 {0., 1.}   (flat bit vector)

    Returns:
        stego       : (B, 3, H, W)
        bit_logits  : (B, H*W)     – raw logits for BCEWithLogitsLoss
    """

    def __init__(self, hidden_prep: int = 32, hidden_enc: int = 64):
        super().__init__()
        self.prep    = PrepNet(hidden=hidden_prep)
        self.encoder = StegoEncoder(hidden=hidden_enc)
        self.decoder = StegoDecoder(hidden=hidden_enc)

    def bits_to_map(self, secret_bits: torch.Tensor, H: int, W: int) -> torch.Tensor:
        """
        Tile a flat bit vector (B, N) into a spatial map (B, 1, H, W).
        If N < H*W  → tile/repeat; if N > H*W → truncate.
        """
        B, N   = secret_bits.shape
        total  = H * W
        if N < total:
            repeats = (total + N - 1) // N
            tiled   = secret_bits.repeat(1, repeats)[:, :total]
        else:
            tiled = secret_bits[:, :total]
        return tiled.view(B, 1, H, W)

    def forward(self, cover: torch.Tensor, secret_bits: torch.Tensor):
        B, C, H, W   = cover.shape
        secret_map   = self.bits_to_map(secret_bits, H, W)
        prep_secret  = self.prep(secret_map)
        stego        = self.encoder(cover, prep_secret)
        bit_logits   = self.decoder(stego).view(B, -1)     # (B, H*W)
        return stego, bit_logits

    def encode_only(self, cover: torch.Tensor, secret_bits: torch.Tensor) -> torch.Tensor:
        B, C, H, W = cover.shape
        secret_map = self.bits_to_map(secret_bits, H, W)
        return self.encoder(cover, self.prep(secret_map))

    def decode_only(self, stego: torch.Tensor) -> torch.Tensor:
        """Returns recovered bit probabilities in [0, 1], shape (B, H*W)."""
        return torch.sigmoid(self.decoder(stego).view(stego.size(0), -1))


# ─────────────────────────── Loss Functions ────────────────────────

class StegoLoss(nn.Module):
    """
    Combined loss:
        L = λ_img * MSE(stego, cover) + λ_bit * BCE(logits, target_bits)

    λ_img controls image fidelity; λ_bit controls bit recovery accuracy.
    Start with λ_img = 1.0, λ_bit = 1.0 and anneal λ_bit upward.
    """

    def __init__(self, lambda_img: float = 1.0, lambda_bit: float = 1.0):
        super().__init__()
        self.lambda_img = lambda_img
        self.lambda_bit = lambda_bit
        self.bce        = nn.BCEWithLogitsLoss()
        self.mse        = nn.MSELoss()

    def forward(
        self,
        stego:      torch.Tensor,   # (B, 3, H, W)
        cover:      torch.Tensor,   # (B, 3, H, W)
        bit_logits: torch.Tensor,   # (B, N)
        target_bits: torch.Tensor,  # (B, N)  floats in {0,1}
    ) -> Tuple[torch.Tensor, dict]:

        img_loss = self.mse(stego, cover)
        bit_loss = self.bce(bit_logits, target_bits)
        total    = self.lambda_img * img_loss + self.lambda_bit * bit_loss

        return total, {
            "total":    total.item(),
            "img_loss": img_loss.item(),
            "bit_loss": bit_loss.item(),
        }


# ─────────────────────────── Numpy convenience ─────────────────────

def numpy_to_tensor(img_np: np.ndarray, device="cpu") -> torch.Tensor:
    """
    Convert HxWx3 uint8 numpy image → 1x3xHxW float32 tensor in [0,1].
    """
    t = torch.from_numpy(img_np.astype(np.float32) / 255.0)
    return t.permute(2, 0, 1).unsqueeze(0).to(device)


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """Convert 1x3xHxW float32 tensor → HxWx3 uint8 numpy image."""
    return (t.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)


def bits_to_tensor(bits: np.ndarray, device="cpu") -> torch.Tensor:
    """1-D binary uint8 numpy array → (1, N) float32 tensor."""
    return torch.from_numpy(bits.astype(np.float32)).unsqueeze(0).to(device)
