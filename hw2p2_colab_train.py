"""HW2P2 Colab-ready training and verification script.

This script is designed for Google Colab, but it also runs locally if the
dataset archive or extracted folders are present.

Expected data layout after extraction:

    DATA_ROOT/
        cls_data/
            train/
            dev/
        ver_data/
        sample_submission.csv
        test_pair.csv   # downloaded from Kaggle for final verification submission

If you only have the provided zip in this workspace, the script can extract it
into DATA_ROOT automatically.
"""

from __future__ import annotations

import csv
import os
import random
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, models, transforms
from tqdm.auto import tqdm


@dataclass
class Config:
    data_root: Path = Path("/content/hw2p2")
    archive_path: Path = Path("/content/11-785-f24-hw2p2-verification.zip")
    output_dir: Path = Path("/content/hw2p2_outputs")
    backbone: str = "resnet18"
    image_size: int = 112
    embedding_dim: int = 256
    batch_size: int = 64
    num_workers: int = 2
    epochs: int = 5
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    seed: int = 42
    use_amp: bool = True

    @property
    def train_dir(self) -> Path:
        return self.data_root / "cls_data" / "train"

    @property
    def dev_dir(self) -> Path:
        return self.data_root / "cls_data" / "dev"

    @property
    def ver_dir(self) -> Path:
        return self.data_root / "ver_data"

    @property
    def sample_submission_path(self) -> Path:
        return self.data_root / "sample_submission.csv"

    @property
    def pair_csv_path(self) -> Path:
        return self.data_root / "test_pair.csv"


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def prepare_data_root(cfg: Config) -> None:
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    if cfg.train_dir.exists() and cfg.dev_dir.exists() and cfg.ver_dir.exists():
        return
    if cfg.archive_path.exists():
        cfg.data_root.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(cfg.archive_path) as zf:
            zf.extractall(cfg.data_root)
        return
    raise FileNotFoundError(
        f"Could not find extracted data at {cfg.data_root} or archive at {cfg.archive_path}."
    )


def build_transforms(image_size: int) -> Tuple[transforms.Compose, transforms.Compose]:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.85, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomApply([transforms.ColorJitter(0.2, 0.2, 0.2, 0.1)], p=0.4),
            transforms.RandomGrayscale(p=0.05),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.15), ratio=(0.3, 3.3)),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_tf, eval_tf


class FaceBackbone(nn.Module):
    def __init__(self, backbone_name: str, embedding_dim: int, pretrained: bool = True):
        super().__init__()
        backbone_name = backbone_name.lower()
        if backbone_name == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            backbone = models.resnet18(weights=weights)
            feature_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif backbone_name == "resnet34":
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            backbone = models.resnet34(weights=weights)
            feature_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif backbone_name == "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None
            backbone = models.resnet50(weights=weights)
            feature_dim = backbone.fc.in_features
            backbone.fc = nn.Identity()
        elif backbone_name == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            backbone = models.convnext_tiny(weights=weights)
            feature_dim = backbone.classifier[2].in_features
            backbone.classifier = nn.Identity()
        else:
            raise ValueError(f"Unsupported backbone: {backbone_name}")

        self.backbone = backbone
        self.feature_dim = feature_dim
        self.embedding_dim = embedding_dim
        self.embedding = nn.Sequential(
            nn.Linear(feature_dim, embedding_dim),
            nn.BatchNorm1d(embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
        )
        self.classifier = nn.Linear(embedding_dim, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone(x)
        embeddings = self.embedding(features)
        return embeddings

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embeddings = self.forward_features(x)
        logits = self.classifier(embeddings)
        return embeddings, logits


def create_model(backbone_name: str, embedding_dim: int, num_classes: int, pretrained: bool = True) -> FaceBackbone:
    model = FaceBackbone(backbone_name=backbone_name, embedding_dim=embedding_dim, pretrained=pretrained)
    model.classifier = nn.Linear(model.embedding_dim, num_classes)
    return model


def make_datasets(cfg: Config):
    train_tf, eval_tf = build_transforms(cfg.image_size)
    train_ds = datasets.ImageFolder(cfg.train_dir, transform=train_tf)
    dev_ds = datasets.ImageFolder(cfg.dev_dir, transform=eval_tf)
    return train_ds, dev_ds, train_tf, eval_tf


def make_loaders(cfg: Config, train_ds, dev_ds, device: torch.device):
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
        drop_last=True,
    )
    dev_loader = DataLoader(
        dev_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, dev_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    device: torch.device,
    scaler: torch.cuda.amp.GradScaler | None,
    use_amp: bool,
) -> Tuple[float, float]:
    model.train()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    progress = tqdm(loader, desc="train", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=use_amp and device.type == "cuda"):
            _, logits = model(images)
            loss = criterion(logits, targets)

        if scaler is not None and use_amp and device.type == "cuda":
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        with torch.no_grad():
            preds = logits.argmax(dim=1)
            running_correct += (preds == targets).sum().item()
            running_total += targets.size(0)
            running_loss += loss.item() * targets.size(0)

        progress.set_postfix(loss=running_loss / max(running_total, 1), acc=running_correct / max(running_total, 1))

    return running_loss / max(running_total, 1), running_correct / max(running_total, 1)


@torch.no_grad()
def evaluate_classifier(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    running_loss = 0.0
    running_correct = 0
    running_total = 0

    progress = tqdm(loader, desc="dev", leave=False)
    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        _, logits = model(images)
        loss = criterion(logits, targets)
        preds = logits.argmax(dim=1)
        running_correct += (preds == targets).sum().item()
        running_total += targets.size(0)
        running_loss += loss.item() * targets.size(0)
        progress.set_postfix(loss=running_loss / max(running_total, 1), acc=running_correct / max(running_total, 1))

    return running_loss / max(running_total, 1), running_correct / max(running_total, 1)


def fit_model(cfg: Config, model: nn.Module, train_loader: DataLoader, dev_loader: DataLoader, device: torch.device) -> Path:
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    scaler = torch.cuda.amp.GradScaler(enabled=(cfg.use_amp and device.type == "cuda")) if cfg.use_amp else None

    best_path = cfg.output_dir / f"best_{cfg.backbone}.pt"
    best_acc = -1.0
    history: List[Dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, criterion, device, scaler, cfg.use_amp)
        dev_loss, dev_acc = evaluate_classifier(model, dev_loader, criterion, device)
        scheduler.step()

        row = {
            "epoch": float(epoch),
            "train_loss": float(train_loss),
            "train_acc": float(train_acc),
            "dev_loss": float(dev_loss),
            "dev_acc": float(dev_acc),
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(
            f"Epoch {epoch:02d} | train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"dev_loss={dev_loss:.4f} dev_acc={dev_acc:.4f}"
        )

        if dev_acc > best_acc:
            best_acc = dev_acc
            torch.save(
                {
                    "config": {
                        "data_root": str(cfg.data_root),
                        "archive_path": str(cfg.archive_path),
                        "output_dir": str(cfg.output_dir),
                        "backbone": cfg.backbone,
                        "image_size": cfg.image_size,
                        "embedding_dim": cfg.embedding_dim,
                        "batch_size": cfg.batch_size,
                        "num_workers": cfg.num_workers,
                        "epochs": cfg.epochs,
                        "lr": cfg.lr,
                        "weight_decay": cfg.weight_decay,
                        "label_smoothing": cfg.label_smoothing,
                        "seed": cfg.seed,
                        "use_amp": cfg.use_amp,
                    },
                    "model_state": model.state_dict(),
                    "best_dev_acc": best_acc,
                    "history": history,
                },
                best_path,
            )

    history_path = cfg.output_dir / f"history_{cfg.backbone}.csv"
    if history:
        with history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
    print(f"Best dev acc: {best_acc:.4f}")
    print(f"Checkpoint saved to: {best_path}")
    return best_path


class VerificationImageDataset(Dataset):
    def __init__(self, image_dir: Path, transform=None):
        self.image_dir = Path(image_dir)
        self.transform = transform
        self.paths = sorted(
            [
                p
                for p in self.image_dir.iterdir()
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
            ]
        )

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int):
        path = self.paths[idx]
        image = Image.open(path).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return path.name, image


@torch.no_grad()
def build_embedding_cache(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, torch.Tensor]:
    model.eval()
    cache: Dict[str, torch.Tensor] = {}
    for names, images in tqdm(loader, desc="embed", leave=False):
        images = images.to(device, non_blocking=True)
        embeddings = model.forward_features(images)
        embeddings = F.normalize(embeddings, dim=1)
        for name, embedding in zip(names, embeddings):
            cache[str(name)] = embedding.detach().cpu()
            cache[Path(str(name)).stem] = embedding.detach().cpu()
    return cache


def _resolve_pair_columns(columns: List[str]) -> Tuple[str, str, str]:
    id_col = next((c for c in columns if c.lower() == "id"), columns[0])
    pair_columns = [c for c in columns if c != id_col]
    if len(pair_columns) < 2:
        raise ValueError(f"Could not infer two image columns from: {columns}")
    return id_col, pair_columns[0], pair_columns[1]


def _resolve_ver_name(value: object) -> str:
    text = str(value)
    if Path(text).suffix:
        return Path(text).name
    return f"{text}.jpg"


def score_pairs_from_csv(
    pair_csv_path: Path,
    sample_submission_path: Path,
    embedding_cache: Dict[str, torch.Tensor],
) -> Tuple[List[str], List[Dict[str, str]]]:
    with pair_csv_path.open("r", newline="", encoding="utf-8") as f:
        pair_reader = csv.DictReader(f)
        pair_fields = list(pair_reader.fieldnames or [])
        pair_rows = list(pair_reader)

    with sample_submission_path.open("r", newline="", encoding="utf-8") as f:
        template_reader = csv.DictReader(f)
        template_fields = list(template_reader.fieldnames or [])
        template_rows = list(template_reader)

    _, left_col, right_col = _resolve_pair_columns(pair_fields)

    scores: List[float] = []
    for row in pair_rows:
        left_name = _resolve_ver_name(row[left_col])
        right_name = _resolve_ver_name(row[right_col])

        left_emb = embedding_cache.get(left_name)
        if left_emb is None:
            left_emb = embedding_cache.get(Path(left_name).stem)
        right_emb = embedding_cache.get(right_name)
        if right_emb is None:
            right_emb = embedding_cache.get(Path(right_name).stem)
        if left_emb is None:
            raise KeyError(f"Could not find embedding for {left_name}")
        if right_emb is None:
            raise KeyError(f"Could not find embedding for {right_name}")

        score = F.cosine_similarity(left_emb.unsqueeze(0), right_emb.unsqueeze(0)).item()
        scores.append(score)

    if len(template_rows) != len(scores):
        raise ValueError(
            f"Template length {len(template_rows)} does not match pair file length {len(scores)}."
        )

    for row, score in zip(template_rows, scores):
        row["Label"] = str(score)

    return template_fields, template_rows


def save_submission(df: Tuple[List[str], List[Dict[str, str]]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames, rows = df
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved submission to: {output_path}")


def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)

    prepare_data_root(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds, dev_ds, _, eval_tf = make_datasets(cfg)
    print(f"Train classes: {len(train_ds.classes)}")
    print(f"Train images:  {len(train_ds)}")
    print(f"Dev images:    {len(dev_ds)}")

    if device.type == "cpu":
        cfg.batch_size = min(cfg.batch_size, 16)

    train_loader, dev_loader = make_loaders(cfg, train_ds, dev_ds, device)

    model = create_model(cfg.backbone, cfg.embedding_dim, len(train_ds.classes), pretrained=True)
    model.to(device)

    best_path = fit_model(cfg, model, train_loader, dev_loader, device)

    checkpoint = torch.load(best_path, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)
    model.eval()

    if cfg.pair_csv_path.exists() and cfg.sample_submission_path.exists():
        ver_ds = VerificationImageDataset(cfg.ver_dir, transform=eval_tf)
        ver_loader = DataLoader(
            ver_ds,
            batch_size=cfg.batch_size,
            shuffle=False,
            num_workers=cfg.num_workers,
            pin_memory=(device.type == "cuda"),
        )
        embedding_cache = build_embedding_cache(model, ver_loader, device)
        submission_df = score_pairs_from_csv(
            cfg.pair_csv_path,
            cfg.sample_submission_path,
            embedding_cache,
        )
        submission_path = cfg.output_dir / f"submission_{cfg.backbone}.csv"
        save_submission(submission_df, submission_path)
    else:
        print("Skipping verification submission because test_pair.csv or sample_submission.csv was not found.")


if __name__ == "__main__":
    main()