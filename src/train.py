import argparse
import json as _json
import os

import yaml

from src.trainer.trainer import Trainer


def main():
    parser = argparse.ArgumentParser(description="Train VDA distillation model with config file.")
    parser.add_argument("--config", type=str, required=True, help="Path to config file (json or yaml)")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()

    config_path = args.config
    if config_path.endswith((".yaml", ".yml")):
        with open(config_path, "r") as f:
            config = yaml.safe_load(f)
    elif config_path.endswith(".json"):
        with open(config_path, "r") as f:
            config = _json.load(f)
    else:
        raise ValueError("Config file must be .json or .yaml")

    gpu_ids = config.get("training", {}).get("gpu_ids", config.get("gpu_ids"))
    if gpu_ids is not None and "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_ids)

    num_epochs = config.get("training", {}).get("num_epochs", config.get("num_epochs", 10))
    validate_interval = config.get("training", {}).get("validate_interval", 10)
    resume_path = args.resume if args.resume else config.get("training", {}).get("resume_checkpoint_path", None)

    trainer = Trainer(config_path)
    trainer.train(num_epochs, validate_interval=validate_interval, resume_path=resume_path)


if __name__ == "__main__":
    main()
