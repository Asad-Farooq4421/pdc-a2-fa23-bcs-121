import os
import sys
import json
import time
import random
from pathlib import Path
import pandas as pd
from PIL import Image

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

# --- Configuration ---
STUDENT_ID = "FA23-BCS-121"
SEED = 758852693
TR_FRAC = 0.70
TE_FRAC = 0.20

INITIAL_EPOCHS = 16
RETRAIN_EPOCHS = 5
REPLAY_SAMPLES = 30000
BATCH_SIZE = 128
NUM_WORKERS = 4

WORKING_DIR = Path("/kaggle/working")
INPUT_DIR = Path("/kaggle/input")


def find_food101_root(base_dir: Path) -> Path:
    for p in base_dir.rglob("classes.txt"):
        if p.parent.name == "meta":
            return p.parent.parent
    raise FileNotFoundError("Could not locate food-101 root containing meta/classes.txt")


def deterministic_split(seed: int, food_dir: Path, tr=0.70, te=0.20):
    meta = food_dir / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):
        for l in open(meta / name):
            if l.strip():
                per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]
        test += ids[a:b]
        reserved += ids[b:]
    return sorted(classes), train, test


class Food101Dataset(Dataset):
    def __init__(self, samples, img_root: Path, transform=None):
        self.samples = samples
        self.img_root = img_root
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_id, label = self.samples[idx]
        img_path = self.img_root / f"{img_id}.jpg"
        with Image.open(img_path) as img:
            img = img.convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def evaluate(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return correct / total if total > 0 else 0.0


def benchmark_single_gpu(train_loader, num_classes):
    print("=== BENCHMARK: 1-GPU SINGLE EPOCH TIMING ===")
    single_dev = torch.device("cuda:0")
    bench_model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    bench_model.fc = nn.Linear(bench_model.fc.in_features, num_classes)
    bench_model = bench_model.to(single_dev)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(bench_model.parameters(), lr=3e-4, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    bench_model.train()
    torch.cuda.synchronize()
    t0 = time.time()
    for images, labels in train_loader:
        images = images.to(single_dev, non_blocking=True)
        labels = labels.to(single_dev, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            outputs = bench_model(images)
            loss = criterion(outputs, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    one_gpu_sec = time.time() - t0
    print(f"[Speedup Benchmark] 1-GPU Epoch Time: {one_gpu_sec:.2f}s")

    del bench_model, optimizer, scaler
    torch.cuda.empty_cache()
    return one_gpu_sec


def main():
    torch.manual_seed(SEED)
    random.seed(SEED)

    gpu_count = torch.cuda.device_count()
    print(f"Detected GPUs: {gpu_count}")
    for i in range(gpu_count):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    device = torch.device("cuda" if gpu_count > 0 else "cpu")

    food_dir = find_food101_root(INPUT_DIR)
    img_root = food_dir / "images"
    classes, train_ids, test_ids = deterministic_split(SEED, food_dir, TR_FRAC, TE_FRAC)
    class_to_idx = {c: i for i, c in enumerate(classes)}
    print(f"Split ready: classes={len(classes)}, train={len(train_ids)}, test={len(test_ids)}")

    ckpt_dir = INPUT_DIR / "fa23-bcs-121-food101-checkpoints"
    batch_dir = INPUT_DIR / "fa23-bcs-121-food101-batches"
    ckpt_path = ckpt_dir / "model.pt"
    prev_metrics_path = ckpt_dir / "metrics.json"

    is_retrain = ckpt_path.exists()

    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, len(classes))

    if is_retrain:
        print("=== MODE: RETRAIN ===")
        checkpoint = torch.load(ckpt_path, map_location="cpu")
        state_dict = checkpoint["model_state_dict"] if "model_state_dict" in checkpoint else checkpoint
        model.load_state_dict(state_dict)

        prev_metrics = json.loads(prev_metrics_path.read_text()) if prev_metrics_path.exists() else {}
        first_gpus = prev_metrics.get("gpus", gpu_count)
        first_train_minutes = prev_metrics.get("train_minutes", 45.0)
        prev_ver = prev_metrics.get("model_version", "build-1")
        try:
            ver_num = int(str(prev_ver).split("-")[-1]) + 1
        except ValueError:
            ver_num = 2
        model_version = f"build-{ver_num}"

        csv_files = sorted([f for f in batch_dir.glob("*.csv") if f.name != "batch_00.csv"])
        if not csv_files:
            raise RuntimeError("Retrain triggered but no new batch CSV found in batches dataset!")
        latest_csv = csv_files[-1]
        trained_on_batch = latest_csv.stem
        print(f"Loading batch file: {latest_csv.name} (trained_on_batch={trained_on_batch})")

        df = pd.read_csv(latest_csv)
        batch_samples = [
            (str(row["image_id"]).strip(), class_to_idx[str(row["label"]).strip()])
            for _, row in df.iterrows()
        ]
        replay_ids = random.sample(train_ids, min(REPLAY_SAMPLES, len(train_ids)))
        replay_samples = [(img_id, class_to_idx[img_id.split("/")[0]]) for img_id in replay_ids]

        train_samples = batch_samples + replay_samples
        epochs = RETRAIN_EPOCHS
        lr = 1e-4
    else:
        print("=== MODE: INITIAL FULL TRAINING ===")
        train_samples = [(img_id, class_to_idx[img_id.split("/")[0]]) for img_id in train_ids]
        epochs = INITIAL_EPOCHS
        lr = 3e-4
        trained_on_batch = "none"
        model_version = "build-1"

    test_samples = [(img_id, class_to_idx[img_id.split("/")[0]]) for img_id in test_ids]

    train_ds = Food101Dataset(train_samples, img_root, transform=train_transform)
    test_ds = Food101Dataset(test_samples, img_root, transform=test_transform)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True,
        num_workers=NUM_WORKERS, pin_memory=True, drop_last=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=True
    )

    one_gpu_sec = None
    if not is_retrain and gpu_count > 1:
        one_gpu_sec = benchmark_single_gpu(train_loader, len(classes))

    model = model.to(device)
    if gpu_count > 1:
        model = nn.DataParallel(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler("cuda")

    start_time = time.time()
    epoch_times = []
    for epoch in range(1, epochs + 1):
        torch.cuda.synchronize()
        ep_start = time.time()
        model.train()
        running_loss = 0.0
        for step, (images, labels) in enumerate(train_loader, 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda"):
                outputs = model(images)
                loss = criterion(outputs, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()

        scheduler.step()
        torch.cuda.synchronize()
        ep_sec = time.time() - ep_start
        epoch_times.append(ep_sec)
        print(f"Epoch [{epoch}/{epochs}] - Loss: {running_loss / len(train_loader):.4f} - Time: {ep_sec:.2f}s")

    if one_gpu_sec is not None and epoch_times:
        avg_two_gpu_sec = sum(epoch_times) / len(epoch_times)
        speedup = one_gpu_sec / avg_two_gpu_sec
        print(f"[Speedup Summary] 1-GPU: {one_gpu_sec:.2f}s | 2-GPU Avg: {avg_two_gpu_sec:.2f}s | Speedup: {speedup:.2f}x")

    val_acc = evaluate(model, test_loader, device)
    total_minutes = round((time.time() - start_time) / 60.0, 2)
    print(f"Final Test Top-1 Accuracy: {val_acc:.4f} | Elapsed: {total_minutes} min")

    if not is_retrain:
        first_gpus = gpu_count
        first_train_minutes = total_minutes

    raw_model = model.module if hasattr(model, "module") else model
    torch.save({
        "model_state_dict": raw_model.state_dict(),
        "classes": classes
    }, WORKING_DIR / "model.pt")

    metrics = {
        "accuracy": round(float(val_acc), 4),
        "model_version": model_version,
        "trained_on_batch": trained_on_batch,
        "gpus": int(first_gpus),
        "train_minutes": float(first_train_minutes),
        "student_id": STUDENT_ID
    }
    (WORKING_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Saved model.pt and metrics.json:", json.dumps(metrics))


if __name__ == "__main__":
    main()