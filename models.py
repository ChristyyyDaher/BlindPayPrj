# Common model interface and classifiers
from abc import ABC, abstractmethod
from pathlib import Path
from time import perf_counter
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, WeightedRandomSampler
from data_prep import LabelMap


class Model(ABC):
    """Interchangeable training and scoring interface from the OOP lab."""

    @abstractmethod
    def fit(self, train_set, val_set):
        """Fit a model and return a list of epoch metric dictionaries."""

    @abstractmethod
    def predict_scores(self, images):
        """Return class scores (N,K) on a CPU tensor."""

    def validation_app(self, evaluator, scores, labels, target):
        """By default this classifier does not supply app confidence."""
        return {}

    @abstractmethod
    def save(self, path, threshold):
        """Save model parameters to disk."""

    def predict(self, images):
        """Predict one class index per image."""
        return self.predict_scores(images).argmax(dim=1)


class ColorBaseline(Model):
    """Nearest-centroid classifier using tensorized RGB color histograms."""

    def __init__(self, bins=16, batch_size=16):
        self.__bins = bins
        self.__batch_size = batch_size
        self.__centroids = None
        self.__classes = len(LabelMap())

    def histograms(self, images):
        """(N,3,H,W) -> normalized histogram features (N, 3*bins)."""
        n, channels, _, _ = images.shape
        if channels != 3:
            raise ValueError("Expected 3 RGB channels.")
        quantized = (images.clamp(0, 1) * self.__bins).long().clamp_max(self.__bins-1)
        # Merge height and width: each channel becomes a row of pixels.
        pixels = quantized.flatten(2)
        # Give each image/channel its own set of histogram bins.
        offsets = torch.arange(n * channels, device=images.device).view(n, channels, 1) * self.__bins
        idx = (pixels + offsets).reshape(-1)
        # Count all color bins in one tensor operation.
        hist = torch.bincount(idx, minlength=n*channels*self.__bins)
        hist = hist.reshape(n, channels, self.__bins).float()
        hist = hist / hist.sum(dim=2, keepdim=True).clamp_min(1)
        return hist.flatten(1)

    def fit(self, train_set, val_set):
        """Calculate class centroids with one-hot matrix multiplication."""
        xs, ys = [], []
        for images, labels in DataLoader(train_set, batch_size=self.__batch_size, shuffle=False):
            xs.append(self.histograms(images))
            ys.append(labels)
        features, labels = torch.cat(xs), torch.cat(ys)
        one_hot = F.one_hot(labels, num_classes=self.__classes).float()
        counts = one_hot.sum(dim=0)
        if (counts == 0).any():
            raise ValueError("The training set is missing a class.")
        self.__centroids = (one_hot.T @ features) / counts.unsqueeze(1)
        return []

    def predict_scores(self, images):
        """Negative distances; maximum score equals nearest centroid."""
        if self.__centroids is None:
            raise RuntimeError("Fit the baseline first.")
        return -torch.cdist(self.histograms(images.cpu()), self.__centroids)

    def save(self, path, threshold=None):
        """Save the baseline centroids."""
        torch.save({"centroids": self.__centroids, "bins": self.__bins,
                    "labels": LabelMap().names()}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        """Restore saved centroids; baseline always uses CPU."""
        package = torch.load(path, map_location="cpu", weights_only=True)
        if package["labels"] != LabelMap().names():
            raise ValueError("Baseline class ordering does not match.")
        model = cls(package["bins"])
        model.__centroids = package["centroids"]
        return model


class BanknoteNet(nn.Module):
    """MobileNetV2 with a custom final layer and broadcasting normalization."""

    def __init__(self, n_classes, pretrained=True, freeze_backbone=True):
        super().__init__()
        from torchvision.models import mobilenet_v2, MobileNet_V2_Weights
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        self.__backbone = mobilenet_v2(weights=weights)
        self.__frozen = freeze_backbone
        if freeze_backbone:
            for parameter in self.__backbone.features.parameters():
                parameter.requires_grad = False
        n_features = self.__backbone.classifier[1].in_features
        self.__backbone.classifier[1] = nn.Linear(n_features, n_classes)

    def train(self, mode=True):
        """Keep pretrained BatchNorm statistics frozen when freezing features."""
        super().train(mode)
        if self.__frozen:
            self.__backbone.features.eval()
        return self

    def forward(self, images):
        """Normalize with broadcasting, then return raw logits."""
        # Shape (1, 3, 1, 1) broadcasts across the batch, height and width.
        mean = torch.tensor([0.485, 0.456, 0.406], device=images.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=images.device).view(1, 3, 1, 1)
        x = (images - mean) / std
        return self.__backbone(x)


class NetworkModel(Model):
    """Adapter: shares the baseline interface while delegating neural training."""

    def __init__(self, settings, device, path, pretrained=True):
        self.__settings = dict(settings)
        self.__device = torch.device(device)
        self.__path = Path(path)
        self.__network = BanknoteNet(len(LabelMap()), pretrained,
                                     settings.get("freeze_backbone", True))

    def fit(self, train_set, val_set):
        """Train using the Trainer class."""
        trainer = Trainer(self.__network, self.__device, self.__settings, self.__path)
        history = trainer.fit(train_set, val_set)
        # Keep validation and final evaluation on the selected training device.
        return history

    def predict_scores(self, images):
        """Predict logits without building a gradient graph."""
        self.__network.eval()
        with torch.no_grad():
            return self.__network(images.to(self.__device)).cpu()

    def validation_app(self, evaluator, scores, labels, target):
        """Select the app's confidence threshold on validation only."""
        threshold, metrics = evaluator.choose_threshold(scores, labels, target)
        return {"threshold": threshold, "validation_app": metrics}

    def save(self, path, threshold):
        """Save deployment weights and preprocessing/label metadata."""
        torch.save({"model_state": self.__network.state_dict(),
                    "labels": LabelMap().names(),
                    "image_size": self.__settings.get("image_size", 224),
                    "threshold": float(threshold),
                    "freeze_backbone": self.__settings.get("freeze_backbone", True)}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        """Load a local deployment checkpoint without downloading weights."""
        package = torch.load(path, map_location="cpu", weights_only=True)
        if package["labels"] != LabelMap().names():
            raise ValueError("Checkpoint class ordering does not match project labels.")
        settings = {"image_size": package["image_size"],
                    "freeze_backbone": package["freeze_backbone"]}
        result = cls(settings, device, path, pretrained=False)
        result.__network.load_state_dict(package["model_state"])
        result.__network.to(device)
        result.__network.eval()
        return result, package



class Trainer:
    """Train a neural network, validate every epoch, save the best checkpoint."""

    def __init__(self, network, device, settings, checkpoint_path):
        self.__network = network.to(device)
        self.__device = torch.device(device)
        self.__settings = dict(settings)
        self.__checkpoint = Path(checkpoint_path)

    def __evaluate(self, loader, loss_fn):
        """Evaluate without gradients and return image-weighted loss and accuracy."""
        self.__network.eval()
        total_loss = 0.0
        correct = 0
        count = 0
        with torch.no_grad():
            for images, labels in loader:
                images, labels = images.to(self.__device), labels.to(self.__device)
                logits = self.__network(images)
                loss = loss_fn(logits, labels)
                total_loss += loss.item() * labels.numel()
                correct += (logits.argmax(dim=1) == labels).sum().item()
                count += labels.numel()
        return total_loss / count, correct / count

    def fit(self, train_set, val_set):
        """Perform student-course training steps and restore the best model."""
        cfg = self.__settings
        sampler = None
        if cfg.get("balance_physical_groups", False) and hasattr(train_set, "metadata"):
            rows = [train_set.metadata(i) for i in range(len(train_set))]
            group_sizes = {}
            class_groups = {}
            for row in rows:
                group_sizes[row["group"]] = group_sizes.get(row["group"], 0) + 1
                class_groups.setdefault(row["label"], set()).add(row["group"])
            weights = [1.0 / (len(class_groups[row["label"]]) * group_sizes[row["group"]])
                       for row in rows]
            sampler = WeightedRandomSampler(
                weights, num_samples=len(train_set), replacement=True,
                generator=torch.Generator().manual_seed(cfg["seed"]))
        train_loader = DataLoader(
            train_set, batch_size=cfg["batch_size"],
            shuffle=sampler is None, sampler=sampler,
            generator=(torch.Generator().manual_seed(cfg["seed"])
                       if sampler is None else None), num_workers=0)
        val_loader = DataLoader(val_set, batch_size=cfg["batch_size"], shuffle=False,
                                num_workers=0)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = torch.optim.Adam(
            [p for p in self.__network.parameters() if p.requires_grad],
            lr=cfg["learning_rate"])
        use_amp = cfg.get("mixed_precision", False) and self.__device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        best_accuracy = -1.0
        best_loss = float("inf")
        history = []
        self.__checkpoint.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, cfg["epochs"] + 1):
            started = perf_counter()
            self.__network.train()
            total_loss = 0.0
            correct = 0
            count = 0
            for images, labels in train_loader:
                images, labels = images.to(self.__device), labels.to(self.__device)

                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=self.__device.type, enabled=use_amp):
                    logits = self.__network(images)
                    loss = loss_fn(logits, labels)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

                total_loss += loss.item() * labels.numel()
                correct += (logits.argmax(dim=1) == labels).sum().item()
                count += labels.numel()
            val_loss, val_acc = self.__evaluate(val_loader, loss_fn)
            metrics = {"epoch": epoch, "train_loss": total_loss / count,
                       "train_accuracy": correct / count, "val_loss": val_loss,
                       "val_accuracy": val_acc, "seconds": perf_counter() - started}
            history.append(metrics)
            print(f"Epoch {epoch:02d}/{cfg['epochs']}: "
                  f"train_loss={metrics['train_loss']:.4f}, "
                  f"val_loss={val_loss:.4f}, val_acc={val_acc:.3f}, "
                  f"seconds={metrics['seconds']:.1f}", flush=True)
            if val_acc > best_accuracy or (val_acc == best_accuracy and val_loss < best_loss):
                best_accuracy, best_loss = val_acc, val_loss
                torch.save({"model_state": self.__network.state_dict(),
                            "epoch": epoch, "val_accuracy": val_acc,
                            "optimizer_state": optimizer.state_dict()},
                           self.__checkpoint)
        best = torch.load(self.__checkpoint, map_location=self.__device, weights_only=True)
        self.__network.load_state_dict(best["model_state"])
        self.__network.eval()
        return history
