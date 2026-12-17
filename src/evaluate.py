"""Evaluate MM'26 depth predictions on the TartanAir/Tianmou test split.

The public protocol reports the six depth metrics used in the paper after either
per-frame or per-clip least-squares scale-and-shift alignment:
AbsRel, RMSE, RMSElog, delta1, delta2, and delta3.
"""

import argparse
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np
import yaml


def _preset_cuda_visible_devices_from_argv():
    """Apply --gpu before importing torch so CUDA device selection is reliable."""
    raw_gpu = None
    for index, token in enumerate(sys.argv[1:]):
        if token == "--gpu" and index + 2 <= len(sys.argv[1:]):
            raw_gpu = sys.argv[1:][index + 1]
            break
        if token.startswith("--gpu="):
            raw_gpu = token.split("=", 1)[1]
            break
    if raw_gpu is None:
        return None
    gpu_ids = [value.strip() for value in raw_gpu.split(",") if value.strip()]
    if gpu_ids:
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(gpu_ids)
    return gpu_ids or None


os.environ.setdefault("DISABLE_TMCV_LIMIT_CORE", "1")
_PRESET_GPU_IDS = _preset_cuda_visible_devices_from_argv()

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from src.data_loaders.tianmou_tartanair import Test_TartanFolder
from src.data_loaders.split import infer_dataset_root, resolve_dataset_paths
from src.models.model import MyModel as AlignModelVDA


METRIC_NAMES = ("abs_rel", "rmse", "rmse_log", "d1", "d2", "d3")


def resolve_tsd_channel_indices(model_params):
    explicit = model_params.get("tsd_channel_indices")
    if explicit is not None:
        indices = [int(value) for value in explicit]
        if not indices or any(value < 0 for value in indices):
            raise ValueError("model_params.tsd_channel_indices must contain non-negative indices")
        return indices

    input_type = str(model_params.get("tsd_input_type", "td")).lower()
    mapping = {"td": [0], "sd": [1, 2], "tsd": [0, 1, 2]}
    if input_type not in mapping:
        raise ValueError(f"Unsupported model_params.tsd_input_type: {input_type}")
    return mapping[input_type]


def _resolve_channel_stats(values, indices, name):
    values = [float(value) for value in values]
    if len(values) == len(indices):
        return values
    if len(values) > max(indices):
        return [values[index] for index in indices]
    raise ValueError(f"model_params.{name} is incompatible with indices={indices}")


def preprocess_tsd(tsd, model_params, channel_indices):
    """Match the channel preprocessing used by Trainer._select_tsd_channels."""
    if tsd.ndim != 5 or max(channel_indices) >= tsd.shape[2]:
        raise ValueError(
            f"Expected raw TSD [B,T,C,H,W] covering indices={channel_indices}, got {tuple(tsd.shape)}"
        )
    selected = tsd[:, :, channel_indices].contiguous()

    if bool(model_params.get("tsd_td_accumulate", False)):
        for position, original_index in enumerate(channel_indices):
            if original_index == 0:
                selected[:, :, position] = torch.cumsum(selected[:, :, position], dim=1)

    sd_scale = float(model_params.get("tsd_sd_scale_factor", 4.0))
    if sd_scale != 1.0:
        for position, original_index in enumerate(channel_indices):
            if original_index in (1, 2):
                selected[:, :, position] *= sd_scale

    if bool(model_params.get("tsd_apply_channel_norm", False)):
        means = _resolve_channel_stats(
            model_params["tsd_channel_mean"], channel_indices, "tsd_channel_mean"
        )
        stds = _resolve_channel_stats(
            model_params["tsd_channel_std"], channel_indices, "tsd_channel_std"
        )
        mean = selected.new_tensor(means).view(1, 1, -1, 1, 1)
        std = selected.new_tensor(stds).view(1, 1, -1, 1, 1)
        eps = float(model_params.get("tsd_channel_norm_eps", 1e-6))
        selected = (selected - mean) / (std + eps)
    return selected


def preprocess_rgb(rgb):
    """ImageNet normalization used by the RGB anchor branch during training."""
    mean = rgb.new_tensor([123.675, 116.28, 103.53])
    std = rgb.new_tensor([58.395, 57.12, 57.375])
    shape = [1] * rgb.ndim
    shape[-3] = 3
    return ((rgb * 255.0).clamp(0.0, 255.0) - mean.view(shape)) / std.view(shape)


def resize_btchw(tensor, height, width):
    batch, time_steps, channels, _, _ = tensor.shape
    tensor = tensor.reshape(batch * time_steps, channels, *tensor.shape[-2:])
    tensor = F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)
    return tensor.reshape(batch, time_steps, channels, height, width)


def resize_bchw(tensor, height, width):
    return F.interpolate(tensor, size=(height, width), mode="bilinear", align_corners=False)


def pad_btchw(tensor, multiple):
    batch, time_steps, channels, height, width = tensor.shape
    target_h = ((height + multiple - 1) // multiple) * multiple
    target_w = ((width + multiple - 1) // multiple) * multiple
    tensor = tensor.reshape(batch * time_steps, channels, height, width)
    tensor = F.pad(tensor, (0, target_w - width, 0, target_h - height))
    return tensor.reshape(batch, time_steps, channels, target_h, target_w)


def normalize_student_depth_shape(student_depth, batch, time_steps):
    """Normalize model output to [B,T,H,W]."""
    if student_depth.ndim == 4:
        if student_depth.shape[:2] == (batch, time_steps):
            return student_depth
        if student_depth.shape[0] == batch * time_steps and student_depth.shape[1] == 1:
            return student_depth.reshape(batch, time_steps, *student_depth.shape[-2:])
    if student_depth.ndim == 3:
        if student_depth.shape[0] == batch * time_steps:
            return student_depth.reshape(batch, time_steps, *student_depth.shape[-2:])
        if student_depth.shape[0] == batch and time_steps == 1:
            return student_depth.unsqueeze(1)
    raise RuntimeError(
        f"Cannot convert model output {tuple(student_depth.shape)} to [B,T,H,W] "
        f"for B={batch}, T={time_steps}"
    )


def fit_alignment(prediction, target, method="ls_shift", eps=1e-6):
    """Fit one depth alignment transform and return (scale, shift)."""
    prediction = prediction.float().reshape(-1)
    target = target.float().reshape(-1)
    valid = torch.isfinite(prediction) & torch.isfinite(target) & (prediction > 0)
    prediction, target = prediction[valid], target[valid]
    if prediction.numel() == 0 or method == "none":
        return 1.0, 0.0
    if method == "ls_shift":
        pred_mean, target_mean = prediction.mean(), target.mean()
        variance = ((prediction - pred_mean) ** 2).mean()
        if float(variance) < eps:
            return 1.0, 0.0
        scale = ((prediction - pred_mean) * (target - target_mean)).mean() / (variance + eps)
        shift = target_mean - scale * pred_mean
    elif method == "ls":
        scale = (prediction * target).sum() / ((prediction ** 2).sum() + eps)
        shift = prediction.new_tensor(0.0)
    elif method == "median":
        median = prediction.median()
        scale = target.median() / median if abs(float(median)) >= eps else prediction.new_tensor(1.0)
        shift = prediction.new_tensor(0.0)
    else:
        raise ValueError(f"Unsupported alignment method: {method}")
    return float(scale), float(shift)


def compute_depth_metrics(prediction, target, valid_mask, scale, shift, min_depth=0.1, max_depth=80.0):
    valid = valid_mask & torch.isfinite(prediction) & torch.isfinite(target) & (prediction > 0)
    if not bool(valid.any()):
        return None
    prediction = (scale * prediction[valid] + shift).clamp(min_depth, max_depth)
    target = target[valid]
    difference = prediction - target
    log_difference = torch.log(prediction) - torch.log(target)
    ratio = torch.maximum(prediction / target, target / prediction)
    return {
        "abs_rel": float((difference.abs() / target).mean()),
        "rmse": float((difference.square().mean()).sqrt()),
        "rmse_log": float((log_difference.square().mean()).sqrt()),
        "d1": float((ratio < 1.25).float().mean()),
        "d2": float((ratio < 1.25 ** 2).float().mean()),
        "d3": float((ratio < 1.25 ** 3).float().mean()),
    }


def average_metrics(metrics):
    if not metrics:
        raise RuntimeError("No valid depth frames were evaluated")
    return {name: float(np.mean([item[name] for item in metrics])) for name in METRIC_NAMES}


def evaluate_model(
    model,
    val_loader,
    device,
    align_method="ls_shift",
    tsd_preprocess_fn=None,
    anchor_source="batch_cop1",
    resize_h=320,
    resize_w=640,
    patch_multiple=14,
    progress_log_interval=None,
    progress_log_fn=None,
    strict_eval=False,
    **_unused,
):
    """Run one forward per clip batch and compute both alignment protocols."""
    model.eval()
    frame_metrics, clip_metrics = [], []
    evaluated_clips = 0
    anchor_from_batch = str(anchor_source).lower() in {"batch_cop1", "cop1", "from_batch"}

    with torch.inference_mode():
        for step, batch_data in enumerate(tqdm(val_loader, desc="Evaluating"), start=1):
            if len(batch_data) != 7:
                raise ValueError(f"Expected seven dataset fields, got {len(batch_data)}")
            tsd_raw, cop_1, cop_sequence, sparse_depth, valid_depth_frames, _, _ = batch_data
            tsd_raw = tsd_raw.float().to(device, non_blocking=True)
            sparse_depth = sparse_depth.float().to(device, non_blocking=True)
            valid_depth_frames = valid_depth_frames.bool().to(device, non_blocking=True)
            batch_size, time_steps = tsd_raw.shape[:2]

            tsd = tsd_preprocess_fn(tsd_raw) if tsd_preprocess_fn else tsd_raw
            raw_td = tsd_raw[:, :, :1].contiguous()
            if anchor_from_batch:
                anchor = preprocess_rgb(cop_1.float().to(device, non_blocking=True))
            else:
                anchor = preprocess_rgb(cop_sequence[:, 0].float().to(device, non_blocking=True))

            tsd = resize_btchw(tsd, resize_h, resize_w)
            raw_td = resize_btchw(raw_td, resize_h, resize_w)
            sparse_depth = resize_btchw(sparse_depth, resize_h, resize_w)
            anchor = resize_bchw(anchor, resize_h, resize_w)
            anchor = anchor.unsqueeze(1).expand(-1, time_steps, -1, -1, -1).contiguous()

            student_disparity = model(
                pad_btchw(tsd, patch_multiple),
                student_cop_btchw=pad_btchw(anchor, patch_multiple),
                td_btchw=pad_btchw(raw_td, patch_multiple),
                return_dict=False,
            )
            student_disparity = normalize_student_depth_shape(
                student_disparity, batch_size, time_steps
            )[:, :, :resize_h, :resize_w]
            # Keep the reported protocol: convert disparity to depth and restrict
            # predictions to the benchmark range before fitting alignment.
            predicted_depth = (student_disparity + 1e-6).reciprocal().clamp(0.1, 80.0)

            for batch_index in range(batch_size):
                evaluated_clips += 1
                valid_entries = []
                for time_index in range(time_steps):
                    if not bool(valid_depth_frames[batch_index, time_index]):
                        continue
                    target = sparse_depth[batch_index, time_index, 0]
                    prediction = predicted_depth[batch_index, time_index]
                    if strict_eval and not torch.isfinite(student_disparity[batch_index, time_index]).all():
                        raise ValueError(f"Non-finite disparity in clip {evaluated_clips}, frame {time_index}")
                    mask = (
                        torch.isfinite(target)
                        & (target > 0.1)
                        & (target < 80.0)
                        & torch.isfinite(prediction)
                        & (prediction > 0)
                    )
                    if bool(mask.any()):
                        valid_entries.append((prediction, target, mask))

                if strict_eval and len(valid_entries) != 6:
                    raise ValueError(
                        f"TartanAir-CVS clip {evaluated_clips}: expected 6 valid depth frames, "
                        f"got {len(valid_entries)}"
                    )
                if not valid_entries:
                    continue
                clip_scale, clip_shift = fit_alignment(
                    torch.cat([prediction[mask] for prediction, _, mask in valid_entries]),
                    torch.cat([target[mask] for _, target, mask in valid_entries]),
                    method=align_method,
                )
                for prediction, target, mask in valid_entries:
                    frame_scale, frame_shift = fit_alignment(
                        prediction[mask], target[mask], method=align_method
                    )
                    frame_result = compute_depth_metrics(
                        prediction, target, mask, frame_scale, frame_shift
                    )
                    clip_result = compute_depth_metrics(
                        prediction, target, mask, clip_scale, clip_shift
                    )
                    if frame_result is not None:
                        frame_metrics.append(frame_result)
                    if clip_result is not None:
                        clip_metrics.append(clip_result)

            if progress_log_fn and progress_log_interval and step % int(progress_log_interval) == 0:
                progress_log_fn(f"Depth evaluation progress: {step}/{len(val_loader)} steps")

    frame_average = average_metrics(frame_metrics)
    clip_average = average_metrics(clip_metrics)
    merged = {}
    for name, value in frame_average.items():
        merged[f"full_frame_align_{name}"] = value
        merged[f"frame_align_{name}"] = value
    for name, value in clip_average.items():
        merged[f"full_clip_align_{name}"] = value
        merged[f"clip_align_{name}"] = value
    return merged, len(frame_metrics), {"evaluated_clips": evaluated_clips}


def resolve_runtime_training_params(training_params, stage_epoch=None):
    runtime = dict(training_params or {})
    if stage_epoch is None:
        return runtime, None
    matches = [
        stage
        for stage in runtime.get("stages", [])
        if int(stage["start_epoch"]) <= int(stage_epoch) <= int(stage["end_epoch"])
    ]
    if len(matches) > 1:
        raise ValueError(f"Multiple stages match stage_epoch={stage_epoch}")
    if not matches:
        return runtime, None
    matched = dict(matches[0])
    runtime.update(
        {key: value for key, value in matched.items() if key not in {"name", "start_epoch", "end_epoch", "description"}}
    )
    return runtime, matched


def split_by_scene_like_trainer(all_data, test_ratio=0.2, seed=42):
    rng = random.Random(int(seed))
    scenes = defaultdict(list)
    for item in all_data:
        scene = os.path.basename(item["tmc_dataset_path"]).split("_")[0]
        scenes[scene].append(item)
    train_set, test_set = [], []
    for items in scenes.values():
        rng.shuffle(items)
        test_count = int(len(items) * float(test_ratio))
        test_set.extend(items[:test_count])
        train_set.extend(items[test_count:])
    return train_set, test_set


def print_metric_table(title, metrics, prefix):
    print(f"\n{title}")
    print(f"  AbsRel:  {metrics[prefix + 'abs_rel']:.4f}")
    print(f"  RMSE:    {metrics[prefix + 'rmse']:.4f}")
    print(f"  RMSElog: {metrics[prefix + 'rmse_log']:.4f}")
    print(f"  delta1:  {metrics[prefix + 'd1'] * 100:.2f}%")
    print(f"  delta2:  {metrics[prefix + 'd2'] * 100:.2f}%")
    print(f"  delta3:  {metrics[prefix + 'd3'] * 100:.2f}%")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the MM'26 depth model")
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--save_dir", default="outputs/evaluation")
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--use_trainer_val_split", action="store_true")
    parser.add_argument("--trainer_val_split_ratio", type=float, default=0.2)
    parser.add_argument("--trainer_val_split_seed", type=int, default=42)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument(
        "--align_method", default="ls_shift", choices=["ls_shift", "ls", "median", "none"]
    )
    parser.add_argument("--anchor_source")
    parser.add_argument("--stage_epoch", type=int)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    with open(args.config, "r") as file:
        config = yaml.safe_load(file) if args.config.endswith((".yaml", ".yml")) else json.load(file)

    model_params = dict(config.get("model_params", {}))
    channel_indices = resolve_tsd_channel_indices(model_params)
    model_params["tsd_channel_indices"] = channel_indices
    model_params["tsd_in_chans"] = len(channel_indices)
    runtime, matched_stage = resolve_runtime_training_params(config.get("training", {}), args.stage_epoch)
    anchor_source = args.anchor_source or runtime.get("anchor_source", "batch_cop1")
    resize_h = int(runtime.get("resize_h", 320))
    resize_w = int(runtime.get("resize_w", 640))
    patch_multiple = int(runtime.get("patch_multiple", 14))

    with open(config["data"]["data_json"], "r") as file:
        all_data = json.load(file)
    dataset_root = infer_dataset_root(
        config["data"]["data_json"], config["data"].get("dataset_root")
    )
    resolve_dataset_paths(all_data, dataset_root)
    if args.use_trainer_val_split:
        _, evaluation_data = split_by_scene_like_trainer(
            all_data, args.trainer_val_split_ratio, args.trainer_val_split_seed
        )
    else:
        evaluation_data = all_data
    if args.max_samples is not None:
        evaluation_data = evaluation_data[: max(0, args.max_samples)]

    dataset = Test_TartanFolder(test_set=evaluation_data, ctsd=config["data"].get("ctsd", False))
    loader = DataLoader(
        dataset,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=max(0, args.num_workers),
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AlignModelVDA(model_params)
    checkpoint = torch.load(args.ckpt, map_location="cpu", weights_only=True)
    incompatible = model.load_state_dict(
        checkpoint.get("state_dict", checkpoint), strict=False
    )
    unexpected_keys = list(incompatible.unexpected_keys)
    disallowed_missing_keys = [
        key for key in incompatible.missing_keys if not key.startswith("teacher.")
    ]
    if unexpected_keys or disallowed_missing_keys:
        raise RuntimeError(
            "Checkpoint is incompatible with the configured model: "
            f"missing={disallowed_missing_keys}, unexpected={unexpected_keys}"
        )
    if incompatible.missing_keys:
        print(
            f"Reconstructed frozen teacher from {model_params['vda_ckpt']}; "
            f"checkpoint omits {len(incompatible.missing_keys)} teacher keys."
        )
    model.to(device).eval()

    visible_gpu_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    use_data_parallel = visible_gpu_count > 1
    if use_data_parallel:
        model = torch.nn.DataParallel(model, device_ids=list(range(visible_gpu_count)))

    stage_name = matched_stage.get("name") if matched_stage else None
    print(f"Device: {device}; visible GPUs: {visible_gpu_count}")
    print(f"Checkpoint: {args.ckpt}")
    print(f"Stage: {stage_name}; anchor: {anchor_source}; TSD channels: {channel_indices}")
    print(f"Evaluation clips: {len(dataset)}; resolution: {resize_h}x{resize_w}")

    metrics, frame_count, evaluation_summary = evaluate_model(
        strict_eval=True,
        model=model,
        val_loader=loader,
        device=device,
        align_method=args.align_method,
        tsd_preprocess_fn=lambda tensor: preprocess_tsd(tensor, model_params, channel_indices),
        anchor_source=anchor_source,
        resize_h=resize_h,
        resize_w=resize_w,
        patch_multiple=patch_multiple,
    )

    if evaluation_summary["evaluated_clips"] != len(dataset) or frame_count != 6 * len(dataset):
        raise RuntimeError("Incomplete evaluation: clip or frame count mismatch")
    print("\nEvaluation results")
    print(f"Valid depth frames: {frame_count}; clips: {evaluation_summary['evaluated_clips']}")
    print_metric_table("Frame alignment", metrics, "full_frame_align_")
    print_metric_table("Clip alignment", metrics, "full_clip_align_")

    os.makedirs(args.save_dir, exist_ok=True)
    result_path = os.path.join(args.save_dir, "eval_results_vda.json")
    result = {
        "checkpoint": args.ckpt,
        "config": args.config,
        "stage_epoch": args.stage_epoch,
        "stage_name": stage_name,
        "anchor_source": anchor_source,
        "alignment_method": args.align_method,
        "resolution": [resize_h, resize_w],
        "dataset_clips": len(dataset),
        "valid_depth_frames": frame_count,
        "metrics": metrics,
    }
    with open(result_path, "w") as file:
        json.dump(result, file, indent=2)
    print(f"\nSaved: {result_path}")


if __name__ == "__main__":
    main()
