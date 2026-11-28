"""
X-ray image classifier (PyTorch, transfer learning with DenseNet121).

Expected data layout (class names = folder names):
    data/
      train/NORMAL/*.png      train/PNEUMONIA/*.png   (any number of classes)
      val/NORMAL/*.png        val/PNEUMONIA/*.png
      test/...                (optional)

Install:
    pip install torch torchvision scikit-learn matplotlib pillow numpy

Train:
    python xray_model.py train --data data --epochs 15 --out xray_model.pt

Predict (+ Grad-CAM heatmap):
    python xray_model.py predict --model xray_model.pt --image path/to/xray.png --cam cam.png

NOT a medical device. Outputs are for research/education and must not be
used for clinical decisions without proper validation and regulatory approval.
"""
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import classification_report, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]


def get_tfms(size):
    train = transforms.Compose([
        transforms.Grayscale(3),
        transforms.RandomResizedCrop(size, scale=(0.8, 1.0)),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])  # no horizontal flip: heart side matters in chest X-rays
    evalt = transforms.Compose([
        transforms.Grayscale(3),
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize(MEAN, STD),
    ])
    return train, evalt


class XrayNet(nn.Module):
    def __init__(self, n_classes, pretrained=True):
        super().__init__()
        w = models.DenseNet121_Weights.DEFAULT if pretrained else None
        base = models.densenet121(weights=w)
        self.features = base.features
        self.drop = nn.Dropout(0.3)
        self.classifier = nn.Linear(1024, n_classes)

    def forward(self, x, return_fmap=False):
        f = self.features(x)
        pooled = F.adaptive_avg_pool2d(F.relu(f), 1).flatten(1)
        logits = self.classifier(self.drop(pooled))
        return (logits, f) if return_fmap else logits


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        p = F.softmax(model(x.to(device)), 1).cpu().numpy()
        ps.append(p)
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def auc(y, p):
    try:
        if p.shape[1] == 2:
            return roc_auc_score(y, p[:, 1])
        return roc_auc_score(y, p, multi_class="ovr", average="macro")
    except ValueError:
        return float("nan")


def train(a):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_train, t_eval = get_tfms(a.size)
    tr = datasets.ImageFolder(f"{a.data}/train", t_train)
    va = datasets.ImageFolder(f"{a.data}/val", t_eval)
    classes = tr.classes
    print("Classes:", classes, "| device:", device)

    tl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, pin_memory=True)
    vl = DataLoader(va, a.bs, num_workers=a.workers)

    counts = np.bincount(tr.targets, minlength=len(classes))
    weights = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weights.to(device))

    model = XrayNet(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    use_amp = device == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    best = -1
    for ep in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for x, y in tl:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            with torch.autocast(device_type="cuda", enabled=use_amp):
                loss = crit(model(x), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * len(x)
        sched.step()

        y_true, probs = evaluate(model, vl, device)
        acc = (probs.argmax(1) == y_true).mean()
        v_auc = auc(y_true, probs)
        print(f"epoch {ep:02d} loss {total/len(tr):.4f} val_acc {acc:.3f} val_auc {v_auc:.3f}")

        score = v_auc if not np.isnan(v_auc) else acc
        if score > best:
            best = score
            torch.save({"state": model.state_dict(), "classes": classes, "size": a.size}, a.out)
            print("  saved best ->", a.out)

    import os
    if os.path.isdir(f"{a.data}/test"):
        ckpt = torch.load(a.out, map_location=device)
        model.load_state_dict(ckpt["state"])
        te = datasets.ImageFolder(f"{a.data}/test", t_eval)
        y_true, probs = evaluate(model, DataLoader(te, a.bs, num_workers=a.workers), device)
        print("\nTEST RESULTS")
        print(classification_report(y_true, probs.argmax(1), target_names=classes, digits=3))
        print("AUC:", auc(y_true, probs))


def grad_cam(model, x, cls):
    model.eval()
    model.zero_grad()
    logits, fmap = model(x, return_fmap=True)
    fmap.retain_grad()
    logits[0, cls].backward()
    w = fmap.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy()


def predict_single(model_path: str, img_pil: Image.Image, device: str = None):
    """
    Standalone predict function usable by the Streamlit page.
    Returns (classes, probs, cam_array_or_None).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(model_path, map_location=device)
    classes, size = ckpt["classes"], ckpt["size"]
    model = XrayNet(len(classes), pretrained=False).to(device)
    model.load_state_dict(ckpt["state"])
    model.eval()

    _, t_eval = get_tfms(size)
    img_gray = img_pil.convert("L")
    x = t_eval(img_gray).unsqueeze(0).to(device)

    with torch.no_grad():
        probs = F.softmax(model(x), 1)[0].cpu().numpy()

    # Grad-CAM
    x2 = t_eval(img_gray).unsqueeze(0).to(device).requires_grad_(True)
    cam_arr = grad_cam(model, x2, int(probs.argmax()))

    base = np.array(img_gray.resize((size, size))) / 255.0
    import matplotlib.cm as cm
    heat = cm.jet(cam_arr)[..., :3]
    overlay = 0.55 * np.stack([base] * 3, -1) + 0.45 * heat
    overlay_img = Image.fromarray((overlay * 255).astype(np.uint8))

    return classes, probs, overlay_img


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)

    t = sub.add_parser("train")
    t.add_argument("--data", default="data")
    t.add_argument("--out", default="xray_model.pt")
    t.add_argument("--epochs", type=int, default=15)
    t.add_argument("--bs", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-4)
    t.add_argument("--size", type=int, default=224)
    t.add_argument("--workers", type=int, default=4)

    p = sub.add_parser("predict")
    p.add_argument("--model", default="xray_model.pt")
    p.add_argument("--image", required=True)
    p.add_argument("--cam", default=None, help="path to save Grad-CAM overlay")

    args = ap.parse_args()
    train(args) if args.cmd == "train" else predict(args)
