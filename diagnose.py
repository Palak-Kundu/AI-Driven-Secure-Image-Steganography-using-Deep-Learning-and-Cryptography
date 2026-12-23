"""Which factor drives bit accuracy: JPEG, cover image or message? No training."""
import argparse
import numpy as np
import torch
from model import StegoAutoencoder
from robustness import differentiable_jpeg_ste
from train import CoverImageDataset, message_accuracy

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--n_images", type=int, default=64)
p.add_argument("--n_messages", type=int, default=5)
p.add_argument("--img_size", type=int, default=256)
p.add_argument("--msg_bits", type=int, default=1024)
a = p.parse_args()

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
model = StegoAutoencoder().to(device)
model.load_state_dict(torch.load(a.ckpt, map_location=device)["model_state_dict"])
model.eval()

data = CoverImageDataset(a.data_dir, a.img_size)
n = min(a.n_images, len(data))
conditions = [None, "png", 90, 70, 50]                # None = float output, png = rounded to 8 bits
acc = np.zeros((len(conditions), n, a.n_messages))    # condition x image x message
msg = np.zeros_like(acc)                              # after averaging copies

with torch.no_grad():
    for i in range(n):
        cover = data[i].unsqueeze(0).to(device)
        for m in range(a.n_messages):
            bits = torch.randint(0, 2, (1, a.msg_bits), device=device).float()
            stego = model.encode_only(cover, bits)
            target = model.bits_to_map(bits, a.img_size, a.img_size).view(1, -1)
            for c, q in enumerate(conditions):
                if q is None:
                    x = stego
                elif q == "png":
                    x = (stego * 255).round() / 255
                else:
                    x = differentiable_jpeg_ste(stego, q)
                logits = model.decoder(x).view(1, -1)
                acc[c, i, m] = ((logits >= 0).float() == target).float().mean().item()
                msg[c, i, m] = message_accuracy(logits, bits)

print(f"{'condition':<10}{'mean':>8}{'worst img':>11}{'best img':>10}{'msg spread':>12}{'averaged':>10}")
for c, q in enumerate(conditions):
    per_img = acc[c].mean(axis=1)
    name = "clean" if q is None else "8-bit PNG" if q == "png" else f"JPEG {q}"
    print(f"{name:<10}{acc[c].mean():>8.4f}{per_img.min():>11.4f}{per_img.max():>10.4f}"
          f"{acc[c].std(axis=1).mean():>12.4f}{msg[c].mean():>10.4f}")

worst = np.argsort(acc[0].mean(axis=1))[:5]
print("\nHardest covers (clean):")
for i in worst:
    print(f"  {data.paths[i].split('/')[-1]}  {acc[0, i].mean():.4f}")
