import random
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import torchvision.transforms as T
from torchvision.datasets import GTSRB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


set_seed(42)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SyntheticOccluder:
    def __init__(self, occlusion_types=("leaves", "mud", "graffiti")):
        self.occlusion_types = occlusion_types

    def __call__(self, img, rng=None):
        if rng is None:
            rng = random

        img = img.convert("RGBA")
        occ_type = rng.choice(self.occlusion_types)

        if occ_type == "leaves":
            overlay = self._generate_leaves(img.size, rng)
        elif occ_type == "mud":
            overlay = self._generate_mud(img.size, rng)
        else:
            overlay = self._generate_graffiti(img.size, rng)

        combined = Image.alpha_composite(img, overlay)
        return combined.convert("RGB")

    def _generate_leaves(self, size, rng):
        w, h = size
        overlay = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        num_leaves = rng.randint(2, 5)

        leaf_colors = [
            (34, 100, 34, 240),
            (60, 140, 45, 235),
            (139, 90, 43, 240),
            (184, 115, 25, 235),
        ]

        anchor_x = rng.uniform(0.2 * w, 0.8 * w)
        anchor_y = rng.uniform(0.2 * h, 0.8 * h)

        for _ in range(num_leaves):
            cx = anchor_x + rng.uniform(-0.2 * w, 0.2 * w)
            cy = anchor_y + rng.uniform(-0.2 * h, 0.2 * h)
            rx = rng.uniform(0.12 * w, 0.25 * w)
            ry = rng.uniform(0.06 * h, 0.14 * h)
            angle = rng.uniform(0, 360)
            color = rng.choice(leaf_colors)

            pts = []

            for theta in np.linspace(0, 2 * np.pi, 16, endpoint=False):
                px = rx * np.cos(theta)
                py = ry * np.sin(theta) * (1.0 - 0.35 * abs(np.cos(theta)))

                rad = np.deg2rad(angle)

                rot_x = px * np.cos(rad) - py * np.sin(rad) + cx

                rot_y = px * np.sin(rad) + py * np.cos(rad) + cy

                pts.append((rot_x, rot_y))

            draw.polygon(pts, fill=color)

        return overlay.filter(ImageFilter.GaussianBlur(radius=0.4))

    def _generate_mud(self, size, rng):
        w, h = size
        overlay = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        mud_colors = [
            (72, 50, 32, 235),
            (92, 64, 38, 220),
            (58, 42, 28, 245),
        ]

        num_blobs = rng.randint(3, 7)
        cx_base = rng.uniform(0.2 * w, 0.8 * w)
        cy_base = rng.uniform(0.2 * h, 0.8 * h)

        for _ in range(num_blobs):
            cx = cx_base + rng.uniform(-0.22 * w, 0.22 * w)
            cy = cy_base + rng.uniform(-0.22 * h, 0.22 * h)
            rx = rng.uniform(0.08 * w, 0.20 * w)
            ry = rng.uniform(0.08 * h, 0.20 * h)

            pts = []

            for theta in np.linspace(0, 2 * np.pi, 12, endpoint=False):
                jitter = rng.uniform(0.65, 1.35)

                pts.append(
                    (cx + rx * jitter * np.cos(theta), cy + ry * jitter * np.sin(theta))
                )

            draw.polygon(pts, fill=rng.choice(mud_colors))

        for _ in range(rng.randint(15, 35)):
            sx = cx_base + rng.uniform(-0.35 * w, 0.35 * w)
            sy = cy_base + rng.uniform(-0.35 * h, 0.35 * h)
            sr = rng.uniform(1, 2.5)

            draw.ellipse(
                [sx - sr, sy - sr, sx + sr, sy + sr], fill=rng.choice(mud_colors)
            )

        return overlay.filter(ImageFilter.GaussianBlur(radius=0.7))

    def _generate_graffiti(self, size, rng):
        w, h = size
        overlay = Image.new("RGBA", size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(overlay)

        spray_colors = [
            (220, 20, 60, 215),
            (20, 20, 20, 225),
            (0, 190, 255, 215),
            (255, 230, 0, 215),
            (160, 32, 240, 215),
        ]

        color = rng.choice(spray_colors)

        for _ in range(rng.randint(1, 3)):
            num_pts = rng.randint(4, 7)

            pts = [
                (rng.uniform(0.15 * w, 0.85 * w), rng.uniform(0.15 * h, 0.85 * h))
                for _ in range(num_pts)
            ]

            line_width = max(2, int(rng.uniform(0.05 * w, 0.11 * w)))

            draw.line(pts, fill=color, width=line_width, joint="curve")

        return overlay.filter(ImageFilter.GaussianBlur(radius=0.8))


class OccludedGTSRBDataset(Dataset):
    def __init__(
        self,
        base_dataset,
        img_size=64,
        occlusion_prob=0.5,
        is_train=True,
        eval_seed=1234,
    ):
        self.base_dataset = base_dataset
        self.img_size = img_size
        self.occlusion_prob = occlusion_prob
        self.is_train = is_train
        self.eval_seed = eval_seed
        self.occluder = SyntheticOccluder()

        self.resize = T.Resize((img_size, img_size))

        self.train_aug = T.Compose(
            [
                T.ColorJitter(brightness=0.25, contrast=0.25, saturation=0.2),
                T.RandomAffine(degrees=10, translate=(0.06, 0.06), scale=(0.95, 1.05)),
            ]
        )

        self.to_tensor = T.Compose(
            [
                T.ToTensor(),
                T.Normalize(
                    mean=[0.3403, 0.3121, 0.3214], std=[0.2724, 0.2608, 0.2669]
                ),
            ]
        )

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        img, class_label = self.base_dataset[idx]
        img = self.resize(img)

        rng = random if self.is_train else random.Random(self.eval_seed + idx)

        is_occluded = int(rng.random() < self.occlusion_prob)

        if is_occluded:
            img = self.occluder(img, rng=rng)

        if self.is_train:
            img = self.train_aug(img)

        img_tensor = self.to_tensor(img)

        return (
            img_tensor,
            torch.tensor(class_label, dtype=torch.long),
            torch.tensor(is_occluded, dtype=torch.float32),
        )


def get_dataloaders(data_root="./data", batch_size=64, img_size=64):
    print("Loading GTSRB training dataset...", flush=True)

    full_train = GTSRB(root=data_root, split="train", download=True)

    print("Loading GTSRB test dataset...", flush=True)

    test_raw = GTSRB(root=data_root, split="test", download=True)

    print("Splitting training and validation datasets...", flush=True)

    train_len = int(0.85 * len(full_train))
    val_len = len(full_train) - train_len

    train_subset, val_subset = random_split(
        full_train, [train_len, val_len], generator=torch.Generator().manual_seed(42)
    )

    train_ds = OccludedGTSRBDataset(
        train_subset, img_size=img_size, occlusion_prob=0.5, is_train=True
    )

    val_ds = OccludedGTSRBDataset(
        val_subset,
        img_size=img_size,
        occlusion_prob=0.5,
        is_train=False,
        eval_seed=1000,
    )

    test_ds = OccludedGTSRBDataset(
        test_raw, img_size=img_size, occlusion_prob=0.5, is_train=False, eval_seed=9999
    )

    pin = torch.cuda.is_available()

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=pin
    )

    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin
    )

    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=pin
    )

    print("DataLoaders created successfully.", flush=True)

    return train_loader, val_loader, test_loader


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_p=0.1):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=dropout_p),
        )

    def forward(self, x):
        return self.block(x)


class DualHeadTrafficSignCNN(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()

        self.features = nn.Sequential(
            ConvBlock(3, 32, dropout_p=0.05),
            ConvBlock(32, 64, dropout_p=0.10),
            ConvBlock(64, 128, dropout_p=0.15),
            ConvBlock(128, 256, dropout_p=0.20),
            nn.AdaptiveAvgPool2d((2, 2)),
        )

        flat_dim = 256 * 2 * 2

        self.cls_head = nn.Sequential(
            nn.Linear(flat_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

        self.occ_head = nn.Sequential(
            nn.Linear(flat_dim, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, 1),
        )

    def forward(self, x):
        feats = self.features(x)
        feats = torch.flatten(feats, 1)

        cls_logits = self.cls_head(feats)
        occ_logits = self.occ_head(feats).squeeze(1)

        return cls_logits, occ_logits


def evaluate(model, loader, occ_threshold=0.5):
    model.eval()

    all_cls_preds = []
    all_cls_targets = []
    all_occ_probs = []
    all_occ_targets = []

    with torch.no_grad():
        for images, cls_targets, occ_targets in loader:
            images = images.to(DEVICE)

            cls_logits, occ_logits = model(images)

            cls_preds = torch.argmax(cls_logits, dim=1).cpu().numpy()
            occ_probs = torch.sigmoid(occ_logits).cpu().numpy()

            all_cls_preds.append(cls_preds)
            all_cls_targets.append(cls_targets.numpy())
            all_occ_probs.append(occ_probs)
            all_occ_targets.append(occ_targets.numpy())

    cls_preds = np.concatenate(all_cls_preds)
    cls_targets = np.concatenate(all_cls_targets)
    occ_probs = np.concatenate(all_occ_probs)
    occ_targets = np.concatenate(all_occ_targets).astype(int)

    occ_preds = (occ_probs >= occ_threshold).astype(int)

    clean_mask = occ_targets == 0
    occ_mask = occ_targets == 1

    metrics = {
        "cls_acc_overall": accuracy_score(cls_targets, cls_preds),
        "cls_acc_clean": accuracy_score(cls_targets[clean_mask], cls_preds[clean_mask]),
        "cls_acc_occluded": accuracy_score(cls_targets[occ_mask], cls_preds[occ_mask]),
        "occ_precision": precision_score(occ_targets, occ_preds, zero_division=0),
        "occ_recall": recall_score(occ_targets, occ_preds, zero_division=0),
        "occ_f1": f1_score(occ_targets, occ_preds, zero_division=0),
        "occ_roc_auc": roc_auc_score(occ_targets, occ_probs),
        "occ_confusion_matrix": confusion_matrix(occ_targets, occ_preds),
    }

    return metrics


def train_and_evaluate(epochs=20, batch_size=64, lr=1e-3, lambda_occ=1.0):
    print("Starting RoadSignGuard CNN...", flush=True)
    print("Device:", DEVICE, flush=True)

    train_loader, val_loader, test_loader = get_dataloaders(batch_size=batch_size)

    model = DualHeadTrafficSignCNN(num_classes=43).to(DEVICE)

    criterion_cls = nn.CrossEntropyLoss(label_smoothing=0.05)

    criterion_occ = nn.BCEWithLogitsLoss()

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_val_score = 0.0
    best_weights_path = "best_dual_head_cnn.pth"

    print("Starting CNN training...", flush=True)

    for epoch in range(1, epochs + 1):
        print(f"\nStarting Epoch {epoch}/{epochs}", flush=True)

        model.train()
        running_loss = 0.0

        for batch_idx, (images, cls_targets, occ_targets) in enumerate(train_loader):

            if batch_idx % 50 == 0:
                print(
                    f"Epoch {epoch} | Batch {batch_idx + 1}/{len(train_loader)}",
                    flush=True,
                )

            images = images.to(DEVICE)
            cls_targets = cls_targets.to(DEVICE)
            occ_targets = occ_targets.to(DEVICE)

            optimizer.zero_grad()

            cls_logits, occ_logits = model(images)

            loss_cls = criterion_cls(cls_logits, cls_targets)

            loss_occ = criterion_occ(occ_logits, occ_targets)

            loss = loss_cls + lambda_occ * loss_occ

            loss.backward()
            optimizer.step()

            running_loss += loss.item() * images.size(0)

        scheduler.step()

        avg_loss = running_loss / len(train_loader.dataset)

        print(f"Epoch {epoch} training completed. Evaluating...", flush=True)

        val_m = evaluate(model, val_loader)

        combined_score = 0.5 * val_m["cls_acc_overall"] + 0.5 * val_m["occ_f1"]

        if combined_score > best_val_score:
            best_val_score = combined_score
            torch.save(model.state_dict(), best_weights_path)

        print(
            f"Epoch {epoch:02d}/{epochs} | "
            f"Loss: {avg_loss:.4f} | "
            f"Val Cls Acc: {val_m['cls_acc_overall']:.4f} | "
            f"Val Occ Prec: {val_m['occ_precision']:.4f} | "
            f"Val Occ Rec: {val_m['occ_recall']:.4f} | "
            f"Val Occ F1: {val_m['occ_f1']:.4f}",
            flush=True,
        )

    print("\nEvaluating best model on GTSRB test set...", flush=True)

    if not torch.cuda.is_available():
        print("CPU training may take considerable time.", flush=True)

    model.load_state_dict(torch.load(best_weights_path, map_location=DEVICE))

    test_m = evaluate(model, test_loader, occ_threshold=0.5)

    print("\n========== FINAL TEST RESULTS ==========")

    print(
        f"Sign Classification Accuracy (Overall): " f"{test_m['cls_acc_overall']:.4f}"
    )

    print(f"Sign Classification Accuracy (Clean): " f"{test_m['cls_acc_clean']:.4f}")

    print(
        f"Sign Classification Accuracy (Occluded): " f"{test_m['cls_acc_occluded']:.4f}"
    )

    print(f"Occlusion Detection Precision: " f"{test_m['occ_precision']:.4f}")

    print(f"Occlusion Detection Recall: " f"{test_m['occ_recall']:.4f}")

    print(f"Occlusion Detection F1-Score: " f"{test_m['occ_f1']:.4f}")

    print(f"Occlusion Detection ROC-AUC: " f"{test_m['occ_roc_auc']:.4f}")

    print("Occlusion Confusion Matrix:\n", test_m["occ_confusion_matrix"])

    print("\nTraining and evaluation completed successfully.")


if __name__ == "__main__":
    train_and_evaluate(epochs=20, batch_size=64)
