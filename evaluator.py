# Evaluation, confidence and error analysis
import torch
from torch.utils.data import DataLoader
from data_prep import LabelMap
from pathlib import Path
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt





class Evaluator:
    """Collect scores and evaluate models exclusively through their interface."""

    def __init__(self, batch_size=16):
        self.__batch_size = batch_size
        self.__labels = LabelMap()

    def collect(self, model, dataset):
        """Collect ordered predictions and labels without modifying a model."""
        all_scores, all_y = [], []
        for images, labels in DataLoader(dataset, batch_size=self.__batch_size, shuffle=False):
            all_scores.append(model.predict_scores(images))
            all_y.append(labels)
        return torch.cat(all_scores), torch.cat(all_y)

    def confusion_matrix(self, y, pred):
        """Count all (true,predicted) pairs using the tensors lab formula."""
        k = len(self.__labels)
        return torch.bincount(y.long()*k + pred.long(), minlength=k*k).reshape(k, k)

    def confidence_metrics(self, scores, y, threshold):
        """Measure announcements, wrong announcements, rejections and no-note decisions."""
        confidence, pred = scores.softmax(dim=1).max(dim=1)
        no_note = self.__labels.index("NO_BANKNOTE")
        accepted = confidence >= threshold
        announced = accepted & (pred != no_note)
        wrong = announced & (pred != y)
        return {"samples": int(y.numel()), "announced": int(announced.sum()),
                "correct_announcements": int((announced & (pred == y)).sum()),
                "wrong_announcements": int(wrong.sum()),
                "wrong_announcement_rate": float(wrong.sum()) / max(1, int(announced.sum())),
                "rejected": int((~accepted).sum()),
                "no_note_decisions": int((accepted & (pred == no_note)).sum()),
                "wrong_no_note_decisions": int((accepted & (pred == no_note) & (y != no_note)).sum()),
                "note_coverage": float((announced & (y != no_note)).sum()) /
                                 max(1, int((y != no_note).sum()))}

    def choose_threshold(self, scores, y, target_wrong_rate):
        """Pick the most correct announcements under a validation-only error target."""
        # Evaluate every distinct confidence observed on actual bill samples;
        # a fixed 0.01 grid can miss useful operating points entirely.
        no_note = self.__labels.index("NO_BANKNOTE")
        confidence = scores.softmax(dim=1).max(dim=1).values
        bill_confidence = confidence[y != no_note]
        candidates = sorted({float(value) for value in bill_confidence})
        best = None
        for t in candidates:
            m = self.confidence_metrics(scores, y, t)
            if m["announced"] and m["wrong_announcement_rate"] <= target_wrong_rate:
                ranking = (m["correct_announcements"], -m["wrong_announcements"], -t)
                if best is None or ranking > best[0]:
                    best = (ranking, t)
        # A model that cannot meet the target must abstain, not lower the bar on test.
        threshold = best[1] if best else 1.01
        return threshold, self.confidence_metrics(scores, y, threshold)

    def evaluate(self, scores, y, threshold=None):
        """Calculate unthresholded accuracy plus separate app metrics."""
        pred = scores.argmax(dim=1)
        values = {"accuracy": float((pred == y).float().mean()),
                  "samples": int(y.numel()),
                  "confusion": self.confusion_matrix(y, pred).tolist()}
        if threshold is not None:
            values["threshold"] = threshold
            values["app"] = self.confidence_metrics(scores, y, threshold)
        return values

    def mistakes(self, scores, y, dataset, limit=10):
        """Return up to 10 errors to review, including denomination consequences."""
        confidence, pred = scores.softmax(dim=1).max(dim=1)
        indices = (pred != y).nonzero(as_tuple=True)[0].tolist()[:limit]
        errors = []
        for i in indices:
            actual = self.__labels.name(int(y[i]))
            predicted = self.__labels.name(int(pred[i]))
            ac, av = self.__labels.info(actual)
            pc, pv = self.__labels.info(predicted)
            if ac == pc:
                consequence = f"Signed counting error: {pv-av:+,} {ac}"
            elif ac is None:
                consequence = f"Nonexistent money added: {pv:,} {pc}"
            elif pc is None:
                consequence = f"Missed {av:,} {ac}"
            else:
                consequence = f"Wrong currency: {av:,} {ac} recorded as {pv:,} {pc}"
            errors.append({**dataset.metadata(i), "actual": actual, "predicted": predicted,
                           "confidence": float(confidence[i]), "consequence": consequence})
        return errors


class Plotter:
    """Generate figures with meaningful labels and real experimental data."""

    def __init__(self, destination):
        self.__destination = Path(destination)
        self.__destination.mkdir(parents=True, exist_ok=True)
        self.__labels = LabelMap().names()

    def data_figures(self, root, rows):
        """Three dataset views: counts, conditions, training image examples."""
        from PIL import Image
        counts = Counter((r["label"], r["split"]) for r in rows)
        fig, ax = plt.subplots(figsize=(11, 5))
        bottom = [0] * len(self.__labels)
        for split in ("train", "val", "test"):
            values = [counts[label, split] for label in self.__labels]
            ax.bar(self.__labels, values, bottom=bottom, label=split)
            bottom = [a+b for a,b in zip(bottom, values)]
        ax.set_ylabel("Photos"); ax.legend(); ax.tick_params(axis="x", rotation=55)
        fig.tight_layout(); fig.savefig(self.__destination / "01_class_counts.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(7, 4))
        conditions = Counter((r["split"], r["condition"]) for r in rows)
        for i, condition in enumerate(("clean", "difficult")):
            ax.bar([j+(i-.5)*.35 for j in range(3)], [conditions[s, condition] for s in ("train","val","test")],
                   width=.35, label=condition)
        ax.set_xticks(range(3), ["train", "val", "test"]); ax.set_ylabel("Photos"); ax.legend()
        fig.tight_layout(); fig.savefig(self.__destination / "02_conditions.png", dpi=150); plt.close(fig)
        fig, axes = plt.subplots(3, 4, figsize=(11, 7))
        for ax, label in zip(axes.flat, self.__labels):
            row = next(r for r in rows if r["split"] == "train" and r["label"] == label)
            with Image.open(Path(root) / row["path"]) as source:
                ax.imshow(source.convert("RGB"))
            ax.set_title(label, fontsize=9); ax.axis("off")
        fig.tight_layout(); fig.savefig(self.__destination / "03_training_examples.png", dpi=150); plt.close(fig)

    def history(self, history, name):
        """Plot training and validation loss and accuracy."""
        epochs = [x["epoch"] for x in history]
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for split in ("train", "val"):
            axes[0].plot(epochs, [x[f"{split}_loss"] for x in history], label=split)
            axes[1].plot(epochs, [x[f"{split}_accuracy"] for x in history], label=split)
        for ax, title in zip(axes, ("Cross-entropy loss", "Accuracy")):
            ax.set_xlabel("Epoch"); ax.set_title(title); ax.legend()
        fig.tight_layout(); fig.savefig(self.__destination / f"{name}_curves.png", dpi=150); plt.close(fig)

    def confusion(self, matrix, name):
        """Plot counts with true rows and predicted columns."""
        fig, ax = plt.subplots(figsize=(10, 9))
        im = ax.imshow(matrix, cmap="Blues")
        ax.set_xticks(range(len(self.__labels)), self.__labels, rotation=55, ha="right")
        ax.set_yticks(range(len(self.__labels)), self.__labels)
        ax.set_xlabel("Predicted class"); ax.set_ylabel("True class")
        maximum = max(max(row) for row in matrix)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                if value:
                    ax.text(j, i, str(value), ha="center", va="center",
                            color="white" if value > maximum/2 else "black", fontsize=9)
        fig.colorbar(im, ax=ax); fig.tight_layout()
        fig.savefig(self.__destination / f"{name}_confusion.png", dpi=150); plt.close(fig)


