"""
train.py
Training loop for the StegoAutoencoder.

Usage:
    python train.py --data_dir /path/to/images --epochs 100 --batch_size 8

Dataset
    Any folder of RGB images (COCO, ImageNet, DIV2K, etc.).
    Images are centre-cropped / resized to --img_size × --img_size.

Message payload
    Each training step generates a fresh random bitstream whose length is
    fixed at `msg_bits` bits. The model learns to hide and retrieve any bitstream.
"""

import argparse
import os
import json
import math
import time
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

from model import StegoAutoencoder, StegoLoss
from robustness import differentiable_jpeg_ste


# ─────────────────────────── Dataset ───────────────────────────────

class CoverImageDataset(Dataset):
    """Loads RGB images from a flat directory. Returns tensors in [0, 1]."""

    EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp"}

    def __init__(self, root: str, img_size: int = 256):
        self.paths     = sorted(
            p for p in (os.path.join(root, f) for f in os.listdir(root))
            if os.path.splitext(p)[1].lower() in self.EXTENSIONS
        )
        if not self.paths:
            raise RuntimeError(f"No images found in {root}")

        self.transform = transforms.Compose([
            transforms.Resize(img_size),
            transforms.CenterCrop(img_size),
            transforms.ToTensor(),     # → [0, 1]
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img)


# ─────────────────────────── Helpers ───────────────────────────────

def random_bitstream(batch_size: int, msg_bits: int, device) -> torch.Tensor:
    """Generate a batch of random binary messages (B, msg_bits) in {0., 1.}."""
    return torch.randint(0, 2, (batch_size, msg_bits), dtype=torch.float32, device=device)


def accuracy_bits(logits: torch.Tensor, target: torch.Tensor) -> float:
    """Fraction of bits recovered correctly (taking the first msg_bits columns)."""
    n = target.shape[1]
    pred = (logits[:, :n] >= 0).float()
    return (pred == target).float().mean().item()


def message_accuracy(logits: torch.Tensor, secret: torch.Tensor) -> float:
    """Accuracy after averaging every copy of each bit, as pipeline.py decodes."""
    B, total = logits.shape
    k      = secret.shape[1]
    idx    = torch.arange(total, device=logits.device) % k
    sums   = torch.zeros(B, k, device=logits.device).scatter_add_(
        1, idx.expand(B, -1), torch.sigmoid(logits.detach()))
    counts = torch.bincount(idx, minlength=k).float()
    return ((sums / counts >= 0.5).float() == secret).float().mean().item()


# ─────────────────────────── Training loop ─────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[train] Using device: {device}")

    # ── Data ──────────────────────────────────────────────────────
    dataset    = CoverImageDataset(args.data_dir, img_size=args.img_size)
    loader     = DataLoader(dataset, batch_size=args.batch_size,
                            shuffle=True, num_workers=args.workers,
                            pin_memory=True, drop_last=True)
    print(f"[train] Dataset: {len(dataset)} images, {len(loader)} batches/epoch")

    # ── Model ─────────────────────────────────────────────────────
    model    = StegoAutoencoder(hidden_prep=32, hidden_enc=64).to(device)
    loss_fn  = StegoLoss(lambda_img=args.lambda_img, lambda_bit=args.lambda_bit)
    optimizer= optim.Adam(model.parameters(), lr=args.lr)

    os.makedirs(args.ckpt_dir, exist_ok=True)
    history   = []
    best_loss = float("inf")
    start_epoch = 1

    # ── Resume from checkpoint if requested ──────────────────────────
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_loss = ckpt.get("best_loss", ckpt["loss"])
        print(f"[train] Resumed from epoch {ckpt['epoch']} (loss={best_loss:.4f})")

    # Cosine schedule computed from the epoch number and the CURRENT --epochs,
    # so a run can be resumed and extended without reusing the old schedule.
    for group in optimizer.param_groups:
        group["lr"] = group["initial_lr"] = args.lr
    scheduler = optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda e: 0.5 * (1 + math.cos(math.pi * min(e, args.epochs) / args.epochs)),
    )
    scheduler.last_epoch = start_epoch - 1
    for group in optimizer.param_groups:
        group["lr"] = args.lr * scheduler.lr_lambdas[0](start_epoch - 1)

    hist_path = os.path.join(args.ckpt_dir, "history.json")
    if args.resume and os.path.exists(hist_path):
        with open(hist_path) as f:
            history = [r for r in json.load(f) if r["epoch"] < start_epoch]

    # Start from another run's weights only (fresh optimizer, schedule and best loss)
    if args.init:
        if args.resume:
            raise ValueError("Use --init or --resume, not both.")
        ckpt = torch.load(args.init, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"[train] Initialised weights from {args.init}")

    for epoch in range(start_epoch, args.epochs + 1):
        # Ramp the image weight from img_start up to lambda_img
        if args.img_warmup > 0:
            frac = min(1.0, (epoch - 1) / args.img_warmup)
            loss_fn.lambda_img = args.img_start + frac * (args.lambda_img - args.img_start)
        acc_by_type = {"clean": [], "jpeg": []}
        msg_by_type = {"clean": [], "jpeg": []}
        model.train()
        epoch_start = time.time()
        loss_sum, img_sum, bit_sum, acc_sum = 0.0, 0.0, 0.0, 0.0

        for step, covers in enumerate(loader):
            covers = covers.to(device)
            B      = covers.size(0)
            secret = random_bitstream(B, args.msg_bits, device)

            # ─── optionally apply JPEG augmentation during training ────────
            stego, bit_logits = model(covers, secret)
            used_jpeg = args.jpeg_aug and np.random.rand() < 0.5
            if used_jpeg:
                stego_aug = differentiable_jpeg_ste(stego, quality=np.random.randint(50, 91))
                bit_logits = model.decoder(stego_aug).view(B, -1)

            # ─── Tile secret to match spatial size ──────────────────────
            H, W   = covers.shape[2], covers.shape[3]
            total  = H * W
            N      = args.msg_bits
            if N < total:
                repeats  = (total + N - 1) // N
                target_b = secret.repeat(1, repeats)[:, :total]
            else:
                target_b = secret[:, :total]

            loss, breakdown = loss_fn(stego, covers, bit_logits, target_b)

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            acc     = accuracy_bits(bit_logits, target_b)
            loss_sum += breakdown["total"]
            img_sum  += breakdown["img_loss"]
            bit_sum  += breakdown["bit_loss"]
            acc_sum  += acc
            acc_by_type["jpeg" if used_jpeg else "clean"].append(acc)
            msg_by_type["jpeg" if used_jpeg else "clean"].append(message_accuracy(bit_logits, secret))

            if (step + 1) % 50 == 0:
                print(f"  Epoch {epoch}/{args.epochs} | Step {step+1}/{len(loader)} "
                      f"| Loss {breakdown['total']:.4f} | ImgL {breakdown['img_loss']:.4f} "
                      f"| BitL {breakdown['bit_loss']:.4f} | BitAcc {acc:.4f}")

        scheduler.step()
        n      = len(loader)
        record = {
            "epoch":      epoch,
            "loss":       loss_sum / n,
            "img_loss":   img_sum  / n,
            "bit_loss":   bit_sum  / n,
            "bit_acc":    acc_sum  / n,
            "lr":         optimizer.param_groups[0]["lr"],
            "time_s":     round(time.time() - epoch_start, 2),
            "lambda_img": loss_fn.lambda_img,
            "psnr_est":   float(-10 * math.log10(max(img_sum / n, 1e-12))),
            "clean_acc":  float(np.mean(acc_by_type["clean"])) if acc_by_type["clean"] else None,
            "jpeg_acc":   float(np.mean(acc_by_type["jpeg"])) if acc_by_type["jpeg"] else None,
            "clean_msg_acc": float(np.mean(msg_by_type["clean"])) if msg_by_type["clean"] else None,
            "jpeg_msg_acc":  float(np.mean(msg_by_type["jpeg"])) if msg_by_type["jpeg"] else None,
        }
        history.append(record)
        print(f"[Epoch {epoch:3d}] Loss={record['loss']:.4f} | "
              f"ImgL={record['img_loss']:.5f} | BitL={record['bit_loss']:.4f} | "
              f"BitAcc={record['bit_acc']:.4f} | Time={record['time_s']}s")
        show = lambda v: "-" if v is None else f"{v:.4f}"
        print(f"             PSNR~{record['psnr_est']:.1f} dB | clean acc {show(record['clean_acc'])} | "
              f"JPEG acc {show(record['jpeg_acc'])} | lambda_img {record['lambda_img']:.1f}")
        print(f"             after averaging copies: clean {show(record['clean_msg_acc'])} | "
              f"JPEG {show(record['jpeg_msg_acc'])}")

        # ─── Checkpoint ──────────────────────────────────────────────
        # Update best_loss first so latest.pth stores the up-to-date value
        ramping   = args.img_warmup > 0 and epoch <= args.img_warmup
        is_best   = not ramping and record["loss"] < best_loss
        if is_best:
            best_loss = record["loss"]

        # Always save full state so --resume never loses progress
        torch.save({
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "loss": record["loss"],
            "best_loss": best_loss,
            "args": vars(args),
        }, os.path.join(args.ckpt_dir, "latest.pth"))
        if is_best:
            ckpt_path = os.path.join(args.ckpt_dir, "best_model.pth")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": best_loss,
                "args": vars(args),
            }, ckpt_path)
            print(f"  ✓ Saved best checkpoint (loss={best_loss:.4f}) → {ckpt_path}")

        with open(hist_path, "w") as f:
            json.dump(history, f, indent=2)

        if epoch % 10 == 0:
            periodic = os.path.join(args.ckpt_dir, f"epoch_{epoch:03d}.pth")
            torch.save(model.state_dict(), periodic)

    print(f"[train] History saved → {hist_path}")
    return model, history


# ─────────────────────────── CLI ───────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Train CNN Steganography Autoencoder")
    p.add_argument("--data_dir",   required=True,       help="Folder of cover images")
    p.add_argument("--ckpt_dir",   default="checkpoints")
    p.add_argument("--img_size",   type=int, default=256)
    p.add_argument("--msg_bits",   type=int, default=1024,  help="Secret payload size in bits")
    p.add_argument("--epochs",     type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lr",         type=float, default=1e-4)
    p.add_argument("--lambda_img", type=float, default=1.0,  help="Weight for image fidelity loss")
    p.add_argument("--lambda_bit", type=float, default=1.0,  help="Weight for bit recovery loss")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--jpeg_aug",   action="store_true",      help="Enable JPEG augmentation during training")
    p.add_argument("--resume",     default=None,             help="Path to checkpoint to resume from")
    p.add_argument("--img_warmup", type=int, default=0,     help="Epochs to ramp lambda_img (0 = no ramp)")
    p.add_argument("--img_start",  type=float, default=5.0, help="lambda_img at the start of the ramp")
    p.add_argument("--init",       default=None,            help="Load model weights only from a checkpoint")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args)
