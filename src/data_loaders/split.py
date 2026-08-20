"""Deterministic scene-aware train/validation split."""

from __future__ import annotations

import os
import random
from collections import defaultdict
from pathlib import Path


_COP_KEYS = ("0", "1", "2")


def infer_dataset_root(manifest_path: str, configured_root: str | None = None) -> str | None:
    """Resolve the root used by public manifests with relative payload paths.

    An explicit config value takes priority, followed by ``TARTANAIR_CVS_ROOT``.
    For the released ``metadata/*.json`` layout, the dataset root is inferred as
    the parent of ``metadata``. Historical manifests with absolute paths remain
    unchanged and need no dataset root.
    """
    root = configured_root or os.environ.get("TARTANAIR_CVS_ROOT")
    if root:
        return str(Path(root).expanduser().resolve())

    manifest = Path(manifest_path).expanduser().resolve()
    if manifest.parent.name == "metadata":
        return str(manifest.parent.parent)
    return None


def resolve_dataset_paths(samples: list[dict], dataset_root: str | None) -> list[dict]:
    """Resolve relative paths in-place while preserving historical absolute paths."""
    if not dataset_root:
        return samples

    root = Path(dataset_root).expanduser().resolve()

    def resolve(value: str) -> str:
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else root / path)

    for sample in samples:
        if sample.get("tmc_dataset_path"):
            sample["tmc_dataset_path"] = resolve(sample["tmc_dataset_path"])
        for cop_key in _COP_KEYS:
            cop = sample.get(cop_key)
            if not isinstance(cop, dict):
                continue
            if cop.get("cop_spatial_gt_path"):
                cop["cop_spatial_gt_path"] = resolve(cop["cop_spatial_gt_path"])
            for annotation in cop.values():
                if not isinstance(annotation, dict):
                    continue
                left = annotation.get("left")
                if isinstance(left, dict) and left.get("depth_gt_path"):
                    left["depth_gt_path"] = resolve(left["depth_gt_path"])
    return samples


def _scene_name(sample: dict) -> str:
    """Extract the scene prefix used by the MM'26 experiments."""
    dataset_path = sample["tmc_dataset_path"]
    return os.path.basename(dataset_path).split("_")[0]


def split_by_scene(samples: list[dict], test_ratio: float = 0.2, seed: int = 42):
    """Split each scene independently with the experiment's original policy."""
    rng = random.Random(seed)
    scene_to_samples = defaultdict(list)
    for sample in samples:
        scene_to_samples[_scene_name(sample)].append(sample)

    train_set, test_set = [], []
    for scene_samples in scene_to_samples.values():
        scene_samples = list(scene_samples)
        rng.shuffle(scene_samples)
        test_count = int(len(scene_samples) * test_ratio)
        test_set.extend(scene_samples[:test_count])
        train_set.extend(scene_samples[test_count:])
    return train_set, test_set


def stack_organize_train_val_data(samples: list[dict]):
    """Compatibility wrapper used by the final trainer."""
    return split_by_scene(samples, test_ratio=0.2, seed=42)
