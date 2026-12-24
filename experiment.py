# Configuration and experiment orchestration
import argparse
import csv
import json
import random
import shutil
import statistics
import unittest
from datetime import datetime
from pathlib import Path
from data_prep import DataPreparation


def read_config(path):
    """Load JSON settings into a Python dictionary."""
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def set_seed(seed):
    """Fix random choices for a reproducible training run."""
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def create_model(name, config, device, checkpoint):
    """Build the model requested in JSON; the experiment uses one interface."""
    from models import ColorBaseline, NetworkModel
    if name == "baseline":
        return ColorBaseline(config["histogram_bins"], config["batch_size"]), False
    if name == "mobilenet_plain":
        return NetworkModel(config, device, checkpoint, config["pretrained"]), False
    if name == "mobilenet_aug":
        return NetworkModel(config, device, checkpoint, config["pretrained"]), True
    raise ValueError("Unknown model: " + name)


class ExperimentRunner:
    """Run the baseline and two neural versions across three seeds."""

    def __init__(self, config):
        import os
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        import torch
        from evaluator import Evaluator, Plotter
        self.__config = dict(config)
        if "cpu_threads" in config:
            torch.set_num_threads(config["cpu_threads"])
        self.__rows = DataPreparation.read(config["manifest"])
        self.__device = "cuda" if torch.cuda.is_available() else "cpu"
        run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
        self.__out = Path(config["results_root"]) / run_name
        (self.__out / "checkpoints").mkdir(parents=True)
        self.__evaluator = Evaluator(config["batch_size"])
        self.__plotter = Plotter(self.__out / "plots")

    def __dataset(self, split, condition=None, transform=None):
        """Build a dataset using the same fixed photo membership."""
        from dataset import BanknoteDataset
        return BanknoteDataset(
            self.__config["data_root"], self.__rows, split,
            condition, transform, self.__config["image_size"],
            cache_images=self.__config.get("cache_images", False))

    def __write(self, name, data):
        """Save a result dictionary as JSON."""
        with (self.__out / name).open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def run(self):
        """First train and validate all configurations; only then access test data."""
        from augmentations import make_augmentations
        config = self.__config
        self.__write("experiment_config.json", config)
        shutil.copyfile(config["manifest"], self.__out / "manifest.csv")
        self.__plotter.data_figures(config["data_root"], self.__rows)
        val_set = self.__dataset("val")
        runs = []
        print("Training device:", self.__device)

        # Step 1: train and validate. No test inputs are used here.
        for seed in config["seeds"]:
            for name in config["models"]:
                probabilities = (config.get("augmentation_probabilities", [
                    config["augmentation_probability"]])
                    if name == "mobilenet_aug" else [None])
                for probability in probabilities:
                    set_seed(seed)
                    suffix = f"_p{probability:g}" if probability is not None else ""
                    run_name = f"{name}{suffix}_seed{seed}"
                    settings = dict(config)
                    settings["seed"] = seed
                    checkpoint = self.__out / "checkpoints" / f"{run_name}_best.pt"
                    model, use_augmentation = create_model(
                        name, settings, self.__device, checkpoint)

                    transform = None
                    if use_augmentation:
                        transform = make_augmentations(probability)
                    train_set = self.__dataset("train", transform=transform)
                    print(f"\n=== {run_name} ===", flush=True)

                    # Exactly the same interface for the baseline and neural models.
                    history = model.fit(train_set, val_set)
                    if history:
                        self.__plotter.history(history, run_name)
                        self.__write(f"{run_name}_history.json", history)

                    scores, labels = self.__evaluator.collect(model, val_set)
                    result_model = f"{name}_p{probability:g}" if probability is not None else name
                    record = {"model": result_model, "seed": seed,
                              "validation": self.__evaluator.evaluate(scores, labels)}
                    if probability is not None:
                        record["augmentation_probability"] = probability
                    record.update(model.validation_app(
                        self.__evaluator, scores, labels,
                        config["validation_wrong_announcement_target"]))

                    path = self.__out / "checkpoints" / f"{run_name}.pt"
                    model.save(path, record.get("threshold"))
                    runs.append((model, record, path, run_name))

        # Step 2: choose which trained neural version to deploy on validation only.
        candidates = [run for run in runs if "threshold" in run[1]]
        if not candidates:
            raise ValueError("Include a neural model for the webcam application.")
        chosen = max(candidates, key=lambda run: (
            run[1]["validation_app"]["correct_announcements"],
            -run[1]["validation_app"]["wrong_announcements"],
            run[1]["validation"]["accuracy"]))
        shutil.copyfile(chosen[2], self.__out / "deployment.pt")
        self.__write("validation_selection.json", {
            "model": chosen[3],
            "threshold": chosen[1]["threshold"],
            "criterion": "most correct monetary announcements, fewer wrong announcements, then validation accuracy"})
        self.__write("validation_records.json", [run[1] for run in runs])

        # Step 3: final test, separately on real clean and difficult images.
        # Both neural models and the baseline are already fitted. Do not tune on test.
        test_sets = {
            "clean": self.__dataset("test", "clean"),
            "difficult": self.__dataset("test", "difficult")}
        errors = []
        for model, record, _, run_name in runs:
            for condition, test_set in test_sets.items():
                scores, labels = self.__evaluator.collect(model, test_set)
                metrics = self.__evaluator.evaluate(
                    scores, labels, record.get("threshold"))
                record[condition] = metrics
                self.__plotter.confusion(metrics["confusion"], f"{run_name}_{condition}")
                if run_name == chosen[3]:
                    errors.extend(self.__evaluator.mistakes(scores, labels, test_set, limit=10))

        # Step 4: write real evidence for the report.
        errors.sort(key=lambda row: row["condition"] != "difficult")
        self.__write("mistakes_for_manual_review.json", errors[:10])
        records = [run[1] for run in runs]
        self.__write("full_results.json", records)
        self.__summary(records)
        print("Finished. Your results folder is:", self.__out)
        print("Webcam checkpoint:", self.__out / "deployment.pt")

    def __summary(self, records):
        """Export per-seed table and mean +/- sample standard deviation."""
        fields = [
            "model", "augmentation_probability", "seed", "validation_accuracy", "clean_accuracy",
            "difficult_accuracy", "threshold", "clean_wrong_announcements",
            "difficult_wrong_announcements", "clean_rejected", "difficult_rejected"]
        with (self.__out / "per_seed.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            for record in records:
                row = {
                    "model": record["model"],
                    "augmentation_probability": record.get("augmentation_probability", ""),
                    "seed": record["seed"],
                    "validation_accuracy": record["validation"]["accuracy"],
                    "clean_accuracy": record["clean"]["accuracy"],
                    "difficult_accuracy": record["difficult"]["accuracy"],
                    "threshold": record.get("threshold", "")}
                for condition in ("clean", "difficult"):
                    app_metrics = record[condition].get("app", {})
                    row[f"{condition}_wrong_announcements"] = app_metrics.get("wrong_announcements", "")
                    row[f"{condition}_rejected"] = app_metrics.get("rejected", "")
                writer.writerow(row)

        summary = {}
        for name in sorted({record["model"] for record in records}):
            summary[name] = {}
            for condition in ("clean", "difficult"):
                accuracies = [r[condition]["accuracy"] for r in records if r["model"] == name]
                summary[name][condition] = {
                    "mean": statistics.mean(accuracies),
                    "sample_sd": statistics.stdev(accuracies) if len(accuracies) > 1 else None,
                    "n": len(accuracies)}
        augmented_names = [name for name in summary if name.startswith("mobilenet_aug")]
        augmented_name = max(augmented_names, key=lambda name: statistics.mean(
            r["validation"]["accuracy"] for r in records if r["model"] == name),
            default=None)
        if augmented_name and "mobilenet_plain" in summary:
            augmented = summary[augmented_name]["difficult"]["mean"]
            plain = summary["mobilenet_plain"]["difficult"]["mean"]
            improvement = (augmented - plain) * 100
            goal = self.__config["goal_percentage_points"]
            summary["hypothesis"] = {
                "improvement_percentage_points": improvement,
                "goal_percentage_points": goal,
                "augmentation_variant": augmented_name,
                "goal_met": improvement >= goal}
        self.__write("summary.json", summary)


def prepare_data(config):
    """Rebuild the fixed split from current photos and generate dataset plots."""
    manifest = Path(config["manifest"])
    if manifest.exists():
        print(
            f"The fixed dataset manifest already exists: {manifest}\n"
            "Keeping the existing split unchanged. No preparation was done.",
            flush=True)
        return
    preparer = DataPreparation(config["data_root"], config["split_seed"],
                               config["min_photos_per_class"])
    rows = preparer.split(preparer.scan())
    from evaluator import Plotter
    try:
        preparer.write(rows, manifest)
    except FileExistsError:
        print(
            f"The fixed dataset manifest already exists: {manifest}\n"
            "Keeping the existing split unchanged. No preparation was done.",
            flush=True)
        return
    Plotter(Path(config["results_root"]) / "data_figures").data_figures(
        config["data_root"], rows)
    print(f"Prepared {len(rows)} real photos. Manifest: {config['manifest']}")


def run_command():
    """Read a terminal command and call the corresponding project component."""
    parser = argparse.ArgumentParser(description="BlindPay student prototype")
    commands = parser.add_subparsers(dest="command")
    gui = commands.add_parser("gui", help="Open the accessible graphical interface")
    gui.add_argument("--checkpoint", type=Path,
                     help="Path to deployment.pt (defaults to the newest results checkpoint)")
    for name in ("prepare", "train"):
        command = commands.add_parser(name)
        command.add_argument("--config", default="configs/full_experiment.json")
    for name in ("webcam", "photo"):
        command = commands.add_parser(name)
        command.add_argument("--checkpoint", required=True)
        command.add_argument("--mute", action="store_true")
        if name == "webcam":
            command.add_argument("--camera", type=int, default=0)
        else:
            command.add_argument("--image", required=True)
    commands.add_parser("smoke")
    args = parser.parse_args()

    if args.command in (None, "gui"):
        import tkinter as tk
        from interface import Interface
        window = tk.Tk()
        checkpoint = getattr(args, "checkpoint", None)
        if checkpoint is None:
            available = sorted(Path("results").glob("*/deployment.pt"),
                               key=lambda path: path.stat().st_mtime, reverse=True)
            checkpoint = available[0] if available else None
        app = Interface(window, checkpoint if checkpoint and checkpoint.is_file() else None)
        window.mainloop()
        app.voice.worker.join(timeout=6)
    elif args.command == "prepare":
        prepare_data(read_config(args.config))
    elif args.command == "train":
        ExperimentRunner(read_config(args.config)).run()
    elif args.command == "smoke":
        suite = unittest.defaultTestLoader.discover("tests")
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() else 1)
    else:
        from app import BlindPayApp
        app = BlindPayApp(args.checkpoint, speech=not args.mute)
        if args.command == "webcam":
            app.webcam(args.camera)
        else:
            app.photo(args.image)
