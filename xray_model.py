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

For inference only (the deployed app) you just need: torch torchvision pillow numpy.
scikit-learn is only imported when training.

NOT a medical device. Outputs are for research/education and must not be
used for clinical decisions without proper validation and regulatory approval.
"""
import argparse
import base64
import io
import os
import threading
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, models, transforms

# Where the trained weights live. Override with the XRAY_MODEL_PATH env var.
DEFAULT_MODEL_PATH = os.environ.get("XRAY_MODEL_PATH", str(Path(__file__).resolve().parent / "xray_model.pt"))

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
    from sklearn.metrics import roc_auc_score  # training-only dependency

    try:
        if p.shape[1] == 2:
            return roc_auc_score(y, p[:, 1])
        return roc_auc_score(y, p, multi_class="ovr", average="macro")
    except ValueError:
        return float("nan")


def train(a):
    from sklearn.metrics import classification_report  # training-only dependency

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t_train, t_eval = get_tfms(a.size)
    tr = datasets.ImageFolder(f"{a.data}/train", t_train)
    va = datasets.ImageFolder(f"{a.data}/val", t_eval)
    classes = tr.classes
    print("Classes:", classes, "| device:", device)

    tl = DataLoader(tr, a.bs, shuffle=True, num_workers=a.workers, pin_memory=(device == "cuda"))
    vl = DataLoader(va, a.bs, num_workers=a.workers)

    counts = np.bincount(tr.targets, minlength=len(classes))
    weights = torch.tensor(counts.sum() / (len(classes) * counts), dtype=torch.float32)
    crit = nn.CrossEntropyLoss(weight=weights.to(device))

    model = XrayNet(len(classes)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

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

    if os.path.isdir(f"{a.data}/test"):
        ckpt = torch.load(a.out, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state"])
        te = datasets.ImageFolder(f"{a.data}/test", t_eval)
        y_true, probs = evaluate(model, DataLoader(te, a.bs, num_workers=a.workers), device)
        print("\nTEST RESULTS")
        print(classification_report(y_true, probs.argmax(1), target_names=classes, digits=3))
        print("AUC:", auc(y_true, probs))


def _cam_from_activations(logits, fmap, cls, out_size):
    """Grad-CAM heatmap (H, W) in [0, 1] from one forward pass's logits + feature map."""
    fmap.retain_grad()
    logits[0, cls].backward()
    w = fmap.grad.mean((2, 3), keepdim=True)
    cam = F.relu((w * fmap).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=out_size, mode="bilinear", align_corners=False)[0, 0]
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
    return cam.detach().cpu().numpy()


def grad_cam(model, x, cls):
    """Kept for CLI use / backwards compatibility."""
    model.eval()
    model.zero_grad()
    logits, fmap = model(x, return_fmap=True)
    return _cam_from_activations(logits, fmap, cls, x.shape[2:])


_MODEL_CACHE = {}
_MODEL_LOCK = threading.Lock()


def load_model(model_path=None, device=None):
    """Load (and cache) the trained network so it is read from disk only once per process."""
    model_path = str(model_path or DEFAULT_MODEL_PATH)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (model_path, device)
    with _MODEL_LOCK:
        if key not in _MODEL_CACHE:
            if not Path(model_path).exists():
                raise FileNotFoundError(f"X-ray model weights not found at {model_path}")
            ckpt = torch.load(model_path, map_location=device, weights_only=True)
            classes, size = ckpt["classes"], ckpt["size"]
            model = XrayNet(len(classes), pretrained=False).to(device)
            model.load_state_dict(ckpt["state"])
            model.eval()
            for p in model.parameters():  # inference only: we need grads w.r.t. the input, not weights
                p.requires_grad_(False)
            _MODEL_CACHE[key] = (model, classes, size)
        return _MODEL_CACHE[key]


def _jet(x):
    """Minimal numpy version of matplotlib's 'jet' colormap (avoids a matplotlib dependency)."""
    r = np.clip(1.5 - np.abs(4 * x - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * x - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * x - 1), 0, 1)
    return np.stack([r, g, b], -1)


def predict_single(model_path, img_pil, device=None):
    """
    Predict one PIL image. Returns (classes, probs, grad_cam_overlay_PIL_image).
    Runs a single forward + backward pass.
    """
    model, classes, size = load_model(model_path, device)
    dev = next(model.parameters()).device

    _, t_eval = get_tfms(size)
    img_gray = img_pil.convert("L")
    x = t_eval(img_gray).unsqueeze(0).to(dev).requires_grad_(True)

    with torch.enable_grad():
        logits, fmap = model(x, return_fmap=True)
        probs = F.softmax(logits, 1)[0].detach().cpu().numpy()
        cam = _cam_from_activations(logits, fmap, int(probs.argmax()), x.shape[2:])

    base = np.array(img_gray.resize((size, size))) / 255.0
    overlay = 0.55 * np.stack([base] * 3, -1) + 0.45 * _jet(cam)
    overlay_img = Image.fromarray((np.clip(overlay, 0, 1) * 255).astype(np.uint8))
    return classes, probs, overlay_img


def predict_payload(img_pil, model_path=None):
    """
    JSON-serialisable prediction result, shared by the FastAPI endpoint and the
    Streamlit "direct" engine so both return exactly the same structure.
    """
    classes, probs, overlay = predict_single(model_path or DEFAULT_MODEL_PATH, img_pil)
    top = int(np.argmax(probs))
    buf = io.BytesIO()
    overlay.save(buf, format="PNG")
    return {
        "prediction": classes[top],
        "confidence": float(probs[top]),
        "classes": list(classes),
        "probabilities": {c: float(p) for c, p in zip(classes, probs)},
        "gradcam_png_b64": base64.b64encode(buf.getvalue()).decode("ascii"),
        "disclaimer": "Research/education prototype. Not a medical device; not for clinical decisions.",
    }


def predict(a):
    """CLI: python xray_model.py predict --image x.png [--cam cam.png]"""
    img = Image.open(a.image)
    classes, probs, overlay = predict_single(a.model, img)
    for c, p in sorted(zip(classes, probs), key=lambda t: -t[1]):
        print(f"{c:<15} {p:.4f}")
    if a.cam:
        overlay.save(a.cam)
        print("Grad-CAM saved ->", a.cam)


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
