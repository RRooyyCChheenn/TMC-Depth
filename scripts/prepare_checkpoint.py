"""Export the selected training checkpoint as a release inference checkpoint."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import torch


EXPECTED_SOURCE_SHA256 = "6c66bc0a9507a5a08a9dff8309a5a76f64b0d3d22a6a17a56541c15f876d111b"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Stage-5 training checkpoint")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/mm26_depth_vits.pth"),
        help="Release checkpoint path",
    )
    parser.add_argument(
        "--skip-hash-check",
        action="store_true",
        help="Allow a source file whose checksum differs from the selected checkpoint",
    )
    args = parser.parse_args()

    source_hash = sha256(args.input)
    if not args.skip_hash_check and source_hash != EXPECTED_SOURCE_SHA256:
        raise ValueError(
            f"Unexpected source checkpoint SHA256: {source_hash}; "
            f"expected {EXPECTED_SOURCE_SHA256}"
        )

    checkpoint = torch.load(args.input, map_location="cpu", weights_only=True)
    if int(checkpoint.get("epoch", -1)) != 79:
        raise ValueError(f"Expected epoch 79, got {checkpoint.get('epoch')}")

    state_dict = checkpoint.get("state_dict", checkpoint)
    # The frozen teacher is reconstructed from the official VDA checkpoint.
    # Removing it avoids publishing a duplicate copy in the method checkpoint.
    release_state = {
        key: value
        for key, value in state_dict.items()
        if not key.removeprefix("module.").startswith("teacher.")
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": release_state,
            "source_epoch": 79,
            "source_sha256": source_hash,
            "model": "mm26_depth_vits",
        },
        args.output,
    )
    print(f"Saved {args.output}")
    print(f"SHA256 {sha256(args.output)}")


if __name__ == "__main__":
    main()
