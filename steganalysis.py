"""Train a small CNN to tell cover images from stego images, then test it on unseen ones."""
import argparse, json, os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from crypto_utils import generate_rsa_keypair, full_encrypt
from ecc import ecc_encode
from pipeline import load_model

p = argparse.ArgumentParser()
p.add_argument("--train_dir", required=True)
p.add_argument("--test_dir", required=True)
p.add_argument("--ckpt", required=True, help="Stego model checkpoint")
p.add_argument("--epochs", type=int, default=60)
p.add_argument("--batch_pairs", type=int, default=16)
p.add_argument("--out", default="steganalysis.json")
a = p.parse_args()

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
stego_model = load_model(a.ckpt, device)
_, public_key = generate_rsa_keypair(2048)
prep = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(256)])


def make_pairs(folder):
    """uint8 covers and stegos, built the same way as pipeline.py."""
    covers, stegos = [], []
    for name in sorted(os.listdir(folder)):
        if not name.lower().endswith((".png", ".jpg", ".jpeg")):
            continue
        img = prep(Image.open(os.path.join(folder, name)).convert("RGB"))
        cover = torch.from_numpy(np.array(img)).permute(2, 0, 1)
        bits = ecc_encode(full_encrypt("Stego test", public_key)["bitstream"], 1024)
        with torch.no_grad():
            out = stego_model.encode_only(cover[None].to(device) / 255.0,
                                          torch.from_numpy(bits).float()[None].to(device))
        covers.append(cover)
        stegos.append((out[0] * 255).round().byte().cpu())
    return torch.stack(covers), torch.stack(stegos)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        # Fixed high-pass filter: removes image content, keeps fine noise
        k = torch.tensor([[-1, 2, -2, 2, -1], [2, -6, 8, -6, 2], [-2, 8, -12, 8, -2],
                          [2, -6, 8, -6, 2], [-1, 2, -2, 2, -1]], dtype=torch.float32) / 12
        self.register_buffer("hp", k.expand(3, 1, 5, 5).clone())

        def block(i, o, pool):
            layers = [nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]
            return nn.Sequential(*layers, *([nn.AvgPool2d(2)] if pool else []))

        self.net = nn.Sequential(block(3, 32, False), block(32, 32, True), block(32, 64, True),
                                 block(64, 128, True), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                 nn.Linear(128, 1))

    def forward(self, x):                 # x in 0-255
        return self.net(F.conv2d(x, self.hp, padding=2, groups=3).clamp(-8, 8)).squeeze(1)


print("Building cover/stego pairs ...")
train_c, train_s = make_pairs(a.train_dir)
test_c, test_s = make_pairs(a.test_dir)
print(f"Train pairs: {len(train_c)} | Test pairs: {len(test_c)}")

det = Detector().to(device)
opt = torch.optim.Adam(det.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)


def scores(x):
    det.eval()
    with torch.no_grad():
        return torch.cat([det(x[i:i + 32].to(device).float()).cpu() for i in range(0, len(x), 32)])


for epoch in range(1, a.epochs + 1):
    det.train()
    total = 0.0
    batches = torch.randperm(len(train_c)).split(a.batch_pairs)
    for idx in batches:
        x = torch.cat([train_c[idx], train_s[idx]]).to(device).float()
        y = torch.cat([torch.zeros(len(idx)), torch.ones(len(idx))]).to(device)
        n = len(idx)
        for i in range(n):                # same flip/rotation for a cover and its stego
            k, flip = int(torch.randint(4, ())), bool(torch.randint(2, ()))
            for j in (i, n + i):
                t = torch.rot90(x[j], k, (1, 2))
                x[j] = t.flip(2) if flip else t
        loss = F.binary_cross_entropy_with_logits(det(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        total += loss.item()
    sched.step()
    if epoch % 5 == 0 or epoch == a.epochs:
        train_acc = ((scores(train_c) <= 0).float().mean() + (scores(train_s) > 0).float().mean()) / 2
        print(f"Epoch {epoch}/{a.epochs} | loss {total / len(batches):.4f} | train acc {train_acc:.3f}")

# Test images are used once, after training; no epoch is picked using them
sc, ss = scores(test_c), scores(test_s)
result = {
    "test_pairs": len(sc),
    "covers_flagged": int((sc > 0).sum()),
    "stegos_flagged": int((ss > 0).sum()),
    "accuracy": float(((sc <= 0).sum() + (ss > 0).sum()) / (2 * len(sc))),
    "auc": float(((ss[:, None] > sc[None, :]).float() + 0.5 * (ss[:, None] == sc[None, :]).float()).mean()),
}
print(json.dumps(result, indent=2))
with open(a.out, "w") as f:
    json.dump(result, f, indent=2)
torch.save(det.state_dict(), os.path.splitext(a.out)[0] + ".pth")
