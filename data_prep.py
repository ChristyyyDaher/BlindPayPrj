# Labels, photo organization, and fixed splits
import csv
import random
from pathlib import Path
from collections import Counter

class LabelMap:
    """A private dictionary linking class names to currency and value."""

    def __init__(self):
        self.__notes = {
            "LBP_5000": ("LBP", 5000),
            "LBP_10000": ("LBP", 10000),
            "LBP_20000": ("LBP", 20000),
            "LBP_50000": ("LBP", 50000),
            "LBP_100000": ("LBP", 100000),
            "USD_1": ("USD", 1),
            "USD_5": ("USD", 5),
            "USD_10": ("USD", 10),
            "USD_20": ("USD", 20),
            "USD_50": ("USD", 50),
            "USD_100": ("USD", 100),
            "NO_BANKNOTE": (None, 0),
        }

    def names(self):
        """Return a copy of the ordered class names."""
        return list(self.__notes)

    def info(self, name):
        """Return the immutable currency/value pair."""
        return self.__notes[name]

    def index(self, name):
        """Convert a class name to its integer label."""
        return self.names().index(name)

    def name(self, index):
        """Convert an integer label to a class name."""
        return self.names()[index]

    def __len__(self):
        return len(self.__notes)


class DataPreparation:
    """Scan real photos and split complete physical-note groups."""

    def __init__(self, root, seed=0, minimum=50):
        self.__root = Path(root)
        self.__seed = seed
        self.__minimum = minimum
        self.__labels = LabelMap()

    def scan(self):
        """Read paths using raw/class/group/condition/photo.jpg."""
        rows = []
        extensions = {".jpg", ".jpeg", ".png", ".webp"}
        for path in sorted(self.__root.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in extensions:
                continue
            parts = path.relative_to(self.__root).parts
            if len(parts) != 4:
                raise ValueError(f"Expected class/group/condition/file: {path}")
            label, note, condition, _ = parts
            if label not in self.__labels.names():
                raise ValueError(f"Unknown class: {label}")
            if condition not in ("clean", "difficult"):
                raise ValueError(f"Use clean or difficult: {path}")
            rows.append({"path": path.relative_to(self.__root).as_posix(),
                         "label": label, "group": f"{label}/{note}",
                         "condition": condition})
        return rows

    def split(self, rows):
        """Split each class by group; reject missing classes and conditions."""
        rng = random.Random(self.__seed)
        result = []
        for label in self.__labels.names():
            subset = [r for r in rows if r["label"] == label]
            groups = sorted({r["group"] for r in subset})
            if len(subset) < self.__minimum or len(groups) < 3:
                raise ValueError(
                    f"{label}: found {len(subset)} photos / {len(groups)} groups. "
                    f"Need >= {self.__minimum} photos and >= 3 groups; 5–10 preferred."
                )
            # Require both conditions in every group, simplifying stratification.
            for group in groups:
                conditions = {r["condition"] for r in subset if r["group"] == group}
                if conditions != {"clean", "difficult"}:
                    raise ValueError(f"{group}: collect both clean and difficult photos.")
            rng.shuffle(groups)
            n_test = max(1, round(len(groups) * 0.2))
            n_val = max(1, round(len(groups) * 0.2))
            n_train = len(groups) - n_test - n_val
            if n_train < 1:
                raise ValueError(f"{label}: insufficient groups.")
            assignments = {}
            for group in groups[:n_train]:
                assignments[group] = "train"
            for group in groups[n_train:n_train+n_val]:
                assignments[group] = "val"
            for group in groups[n_train+n_val:]:
                assignments[group] = "test"
            for row in subset:
                result.append({**row, "split": assignments[row["group"]]})
        self.verify(result)
        return result

    @staticmethod
    def verify(rows):
        """Use sets to assert that physical groups never overlap."""
        groups = {split: {r["group"] for r in rows if r["split"] == split}
                  for split in ("train", "val", "test")}
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            if groups[left].intersection(groups[right]):
                raise ValueError(f"Physical note leakage: {left} and {right}.")
        paths = [r["path"] for r in rows]
        if len(paths) != len(set(paths)):
            raise ValueError("Repeated image paths.")

    def write(self, rows, destination):
        """Write a frozen split manifest."""
        path = Path(destination)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise FileExistsError(f"{path} already exists. Preserve the original split.")
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["path", "label", "group", "condition", "split"])
            writer.writeheader()
            writer.writerows(rows)

    @staticmethod
    def read(path):
        """Load and check a previously prepared manifest."""
        with Path(path).open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        DataPreparation.verify(rows)
        return rows

    def summary(self, rows):
        """Return sample counts by class, split and real condition."""
        return Counter((r["label"], r["split"], r["condition"]) for r in rows)
