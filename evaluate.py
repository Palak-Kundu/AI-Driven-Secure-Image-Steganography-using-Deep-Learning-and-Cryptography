"""Average the pipeline metrics over many validation images (clean PNG transfer)."""
import argparse, contextlib, io, json, os, tempfile
import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from crypto_utils import generate_rsa_keypair
from pipeline import load_model, encode, decode
from metrics import compute_psnr, compute_ssim, compute_ber, chi_square_steganalysis

p = argparse.ArgumentParser()
p.add_argument("--data_dir", required=True)
p.add_argument("--ckpt", required=True)
p.add_argument("--n_images", type=int, default=100)
p.add_argument("--message", default="Stego test")
p.add_argument("--out", default="evaluation.json")
a = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
model = load_model(a.ckpt, device)
private_key, public_key = generate_rsa_keypair(2048)
prep = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256)])
names = sorted(f for f in os.listdir(a.data_dir)
               if f.lower().endswith((".png", ".jpg", ".jpeg")))[:a.n_images]

rows = []
with tempfile.TemporaryDirectory() as tmp:
    cover_path, stego_path = os.path.join(tmp, "cover.png"), os.path.join(tmp, "stego.png")
    for name in names:
        prep(Image.open(os.path.join(a.data_dir, name)).convert("RGB")).save(cover_path)
        with contextlib.redirect_stdout(io.StringIO()):
            bundle, cover, stego, bits = encode(a.message, cover_path, stego_path,
                                                public_key, model, device)
        message, recovered = decode(stego_path, bundle, private_key, model, device)
        rows.append({
            "image": name,
            "psnr": float(compute_psnr(cover, stego)),
            "ssim": float(compute_ssim(cover, stego)),
            "ber": float(compute_ber(bits, recovered)),
            "decrypted": bool(message == a.message),
            "chi2_p_cover": float(chi_square_steganalysis(cover)["avg_p_value"]),
            "chi2_p_stego": float(chi_square_steganalysis(stego)["avg_p_value"]),
        })

print(f"Images: {len(rows)}")
for key in ["psnr", "ssim", "ber", "chi2_p_cover", "chi2_p_stego"]:
    v = np.array([r[key] for r in rows])
    print(f"{key:<13} mean {v.mean():.6f}   min {v.min():.6f}   max {v.max():.6f}")
print(f"Decrypted: {sum(r['decrypted'] for r in rows)} / {len(rows)}")
with open(a.out, "w") as f:
    json.dump(rows, f, indent=2)
print(f"Per-image results saved to {a.out}")
