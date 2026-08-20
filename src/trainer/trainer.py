import csv
import json
import logging
import os
import random
import time
from datetime import datetime

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import yaml
from kornia.filters import spatial_gradient
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from src.data_loaders.tianmou_tartanair import Train_TartanFolder, Test_TartanFolder
from src.data_loaders.tianmou_tartanair import Test_TartanFolder as EvalTestTartanFolder
from src.data_loaders.split import (
    infer_dataset_root,
    resolve_dataset_paths,
    stack_organize_train_val_data,
)
from src.evaluate import evaluate_model as evaluate_depth_metrics
from src.models.model import MyModel as CrossAttentionModel
from src.utils.config import load_config


class MultiScaleGradient(nn.Module):
    """
    Multi-scale gradient loss for depth supervision.
    The input depth tensors are expected to be in the same domain as other depth losses.
    """

    def __init__(self, start_scale: int = 1, num_scales: int = 4):
        super().__init__()
        self.start_scale = int(start_scale)
        self.num_scales = int(num_scales)
        self.multi_scales = [
            nn.AvgPool2d(self.start_scale * (2 ** scale), self.start_scale * (2 ** scale))
            for scale in range(self.num_scales)
        ]

    def forward(self, prediction: torch.Tensor, target: torch.Tensor, mask: torch.Tensor = None, domain: str = "linear"):
        if domain == "linear":
            pred_use = prediction
            tgt_use = target
        elif domain == "log":
            pred_use = torch.log(prediction.clamp(min=1e-6))
            tgt_use = torch.log(target.clamp(min=1e-6))
        else:
            raise ValueError(f"Unsupported domain '{domain}', only 'linear' or 'log' are allowed.")

        diff = pred_use - tgt_use
        loss_value = prediction.new_tensor(0.0)
        valid_scale_count = 0
        for pool in self.multi_scales:
            delta_diff = spatial_gradient(pool(diff))
            is_valid = torch.isfinite(delta_diff)

            if mask is not None:
                mask_downsampled = pool(mask.float()) > 0.99
                mask_expanded = mask_downsampled.unsqueeze(2).expand_as(delta_diff)
                is_valid = is_valid & mask_expanded

            if is_valid.any():
                loss_value = loss_value + torch.abs(delta_diff[is_valid]).mean()
                valid_scale_count += 1

        if valid_scale_count == 0:
            return prediction.new_tensor(0.0)
        return loss_value / valid_scale_count


class Trainer:
    METRIC_BEST_RULES = {
        "full_clip_align_rmse": "lower",
        "full_clip_align_abs_rel": "lower",
        "full_clip_align_rmse_log": "lower",
        "full_clip_align_d1": "higher",
        "full_clip_align_d2": "higher",
        "full_clip_align_d3": "higher",
    }

    def __init__(self, config_path: str):
        self.config = load_config(config_path)

        if not dist.is_initialized():
            dist.init_process_group(backend="nccl")
        self.local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(self.local_rank)
        self.device = torch.device("cuda", self.local_rank)

        # Keep paired ablations comparable while preserving the historical
        # behavior for configs that do not specify a seed.
        seed_cfg = (self.config.get("training", {}) or {}).get("seed")
        self.seed = None if seed_cfg is None else int(seed_cfg)
        self.train_data_generator = None
        self.val_data_generator = None
        self.crop_generator = None
        if self.seed is not None:
            rank_seed = self.seed + self.local_rank
            random.seed(rank_seed)
            np.random.seed(rank_seed)
            torch.manual_seed(rank_seed)
            torch.cuda.manual_seed_all(rank_seed)
            self.train_data_generator = torch.Generator().manual_seed(rank_seed + 10_000)
            self.val_data_generator = torch.Generator().manual_seed(rank_seed + 20_000)
            self.crop_generator = torch.Generator().manual_seed(rank_seed + 30_000)

        model_params = self.config.get("model_params", {}) or {}
        self.tsd_channel_indices = self._resolve_tsd_channel_indices(model_params)
        self.tsd_sd_scale_factor = float(model_params.get("tsd_sd_scale_factor", 4.0))
        self.tsd_td_accumulate = bool(model_params.get("tsd_td_accumulate", False))
        self.tsd_apply_channel_norm = bool(model_params.get("tsd_apply_channel_norm", False))
        self.tsd_channel_norm_eps = float(model_params.get("tsd_channel_norm_eps", 1e-6))
        self.tsd_channel_norm_mean = None
        self.tsd_channel_norm_std = None
        if self.tsd_apply_channel_norm:
            mean_cfg = model_params.get("tsd_channel_mean", None)
            std_cfg = model_params.get("tsd_channel_std", None)
            if mean_cfg is None or std_cfg is None:
                raise ValueError(
                    "When model_params.tsd_apply_channel_norm=true, both "
                    "model_params.tsd_channel_mean and model_params.tsd_channel_std are required."
                )
            self.tsd_channel_norm_mean = self._resolve_channel_stats(
                mean_cfg, name="tsd_channel_mean"
            )
            self.tsd_channel_norm_std = self._resolve_channel_stats(
                std_cfg, name="tsd_channel_std"
            )
            if any(v <= 0 for v in self.tsd_channel_norm_std):
                raise ValueError(
                    f"model_params.tsd_channel_std must be > 0 after selection, "
                    f"got {self.tsd_channel_norm_std}"
                )
        model_params["tsd_in_chans"] = len(self.tsd_channel_indices)
        model_params["tsd_channel_indices"] = list(self.tsd_channel_indices)
        self.model = CrossAttentionModel(config=model_params).to(self.device)
        self.model = DDP(self.model, device_ids=[self.local_rank], find_unused_parameters=True)

        training_cfg = self.config.get("training", {}) or {}
        weight_decay = float(training_cfg.get("weight_decay", 0.0) or 0.0)
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.config["learning_rate"], weight_decay=weight_decay)
        self.depth_grad_loss = MultiScaleGradient(
            start_scale=int(training_cfg.get("depth_grad_start_scale", 1)),
            num_scales=int(training_cfg.get("depth_grad_num_scales", 4)),
        )
        self.depth_grad_domain = str(training_cfg.get("depth_grad_domain", "linear")).lower()
        if self.depth_grad_domain not in ("linear", "log"):
            raise ValueError(
                f"training.depth_grad_domain must be 'linear' or 'log', got {self.depth_grad_domain}"
            )
        self.teacher_depth_loss_type = str(
            training_cfg.get("teacher_depth_loss_type", "zscore_mse")
        ).lower()
        if self.teacher_depth_loss_type not in {"zscore_mse", "silog"}:
            raise ValueError(
                "training.teacher_depth_loss_type must be 'zscore_mse' or 'silog', got "
                f"{self.teacher_depth_loss_type}"
            )
            
        self.enable_real_gt_loss = bool(training_cfg.get("enable_real_gt_loss", True))
        self.enable_real_gt_grad = bool(training_cfg.get("enable_real_gt_grad", False))
        self.student_depth_representation = str(
            training_cfg.get("student_depth_representation", training_cfg.get("depth_representation", "disparity"))
        ).lower()
        if self.student_depth_representation not in ("disparity", "depth"):
            raise ValueError(
                "training.student_depth_representation must be 'disparity' or 'depth', got "
                f"{self.student_depth_representation}"
            )
        self.real_gt_loss_domain = str(training_cfg.get("real_gt_loss_domain", "log")).lower()
        if self.real_gt_loss_domain not in ("linear", "log"):
            raise ValueError(
                f"training.real_gt_loss_domain must be 'linear' or 'log', got {self.real_gt_loss_domain}"
            )
        self.real_gt_min_depth = float(training_cfg.get("real_gt_min_depth", 0.1))
        self.real_gt_max_depth = float(training_cfg.get("real_gt_max_depth", 80.0))
        self.depth_eps = float(training_cfg.get("depth_eps", 1e-6))

        self.experiment_name = self.config.get("experiment_name", "vda_distill_ddp")
        self.exp_dir = os.path.join("stage_all_experiments_decouple", self.experiment_name)
        self.log_dir = os.path.join(self.exp_dir, "logs")
        self.ckpt_dir = os.path.join(self.exp_dir, "checkpoints")
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.tb_dir = os.path.join("experiments", "tensorboard_files", f"{self.experiment_name}_{current_time}")

        log_cfg = self.config.get("logging", {})
        log_level = getattr(logging, log_cfg.get("level", "INFO").upper(), logging.INFO)

        if self.local_rank == 0:
            os.makedirs(self.log_dir, exist_ok=True)
            os.makedirs(self.ckpt_dir, exist_ok=True)
            os.makedirs(self.tb_dir, exist_ok=True)
            with open(os.path.join(self.exp_dir, "config.yaml"), "w") as f:
                yaml.dump(self.config, f, default_flow_style=False)
            logging.basicConfig(
                filename=os.path.join(self.log_dir, f"{self.experiment_name}.log"),
                filemode="w",
                format="%(asctime)s %(message)s",
                level=log_level,
            )
            self.logger = logging.getLogger()
            self.writer = SummaryWriter(log_dir=self.tb_dir)
        else:
            self.logger = None
            self.writer = None

        data_json_path = self.config["data"].get("data_json")
        if not data_json_path:
            raise ValueError("Config must contain ['data']['data_json']")
        with open(data_json_path, "r") as f:
            all_data_path = json.load(f)
        dataset_root = infer_dataset_root(
            data_json_path, self.config["data"].get("dataset_root")
        )
        resolve_dataset_paths(all_data_path, dataset_root)
        train_set_list, test_set_list = stack_organize_train_val_data(all_data_path)

        self.train_dataset = Train_TartanFolder(
            train_set=train_set_list,
            ctsd=self.config["data"].get("ctsd", False),
            augment=True,
        )
        self.val_dataset = Test_TartanFolder(
            test_set=test_set_list,
            ctsd=self.config["data"].get("ctsd", False),
            augment=False,
        )

        data_cfg = self.config.get("data", {}) or {}
        self.default_num_workers = int(data_cfg.get("num_workers", 4))
        self.default_train_batch_size = int(data_cfg.get("batch_size", 8))
        self.default_val_batch_size = int(data_cfg.get("val_batch_size", self.default_train_batch_size))
        self.current_train_batch_size = None
        self.current_val_batch_size = None
        self.current_num_workers = None
        self.train_sampler = None
        self.val_sampler = None
        self.train_loader = None
        self.val_loader = None
        self._rebuild_train_val_loaders(
            train_batch_size=self.default_train_batch_size,
            val_batch_size=self.default_val_batch_size,
            num_workers=self.default_num_workers,
        )

        # Optional test-set depth metric evaluation (same metric set as eval script).
        self.eval_metric_loader = None
        self.enable_eval_test_metrics = bool(training_cfg.get("eval_test_metrics", True))
        self.eval_metric_align_method = str(training_cfg.get("eval_test_align_method", "ls_shift"))
        self.eval_metric_log_interval = int(training_cfg.get("eval_test_log_interval", 50))
        eval_num_workers = int(training_cfg.get("eval_test_num_workers", 2))
        if self.enable_eval_test_metrics and self.local_rank == 0:
            self.eval_metric_dataset = EvalTestTartanFolder(
                test_set=test_set_list,
                ctsd=self.config["data"].get("ctsd", False),
                augment=False,
            )
            self.eval_metric_dataset_size = len(self.eval_metric_dataset)
            self.eval_metric_loader = DataLoader(
                self.eval_metric_dataset,
                batch_size=1,
                shuffle=False,
                num_workers=eval_num_workers,
                pin_memory=True,
                persistent_workers=True if eval_num_workers > 0 else False,
                prefetch_factor=2 if eval_num_workers > 0 else None,
            )

        # Optional: preload weights for starting spatial-temporal training (weights only).
        pretrained_init_path = training_cfg.get("pretrained_init_path", None)
        if pretrained_init_path:
            self.load_pretrained_init(pretrained_init_path)

        if self.local_rank == 0 and self.logger is not None:
            self.logger.info(
                f"TSD channel selection indices={self.tsd_channel_indices}, "
                f"tsd_in_chans={len(self.tsd_channel_indices)}, "
                f"tsd_sd_scale_factor={self.tsd_sd_scale_factor}, "
                f"tsd_td_accumulate={self.tsd_td_accumulate}, "
                f"tsd_apply_channel_norm={self.tsd_apply_channel_norm}"
            )
            if self.tsd_apply_channel_norm:
                self.logger.info(
                    f"TSD channel norm mean={self.tsd_channel_norm_mean}, "
                    f"std={self.tsd_channel_norm_std}, eps={self.tsd_channel_norm_eps}"
                )

    def _resolve_tsd_channel_indices(self, model_params):
        """
        Resolve TSD channels from config.
        Priority:
          1) model_params.tsd_channel_indices (explicit list)
          2) model_params.tsd_input_type in {"td", "sd", "tsd"}
             - td  -> [0]
             - sd  -> [1, 2]
             - tsd -> [0, 1, 2]
        """
        explicit = model_params.get("tsd_channel_indices", None)
        if explicit is not None:
            if not isinstance(explicit, (list, tuple)) or len(explicit) == 0:
                raise ValueError("model_params.tsd_channel_indices must be a non-empty list/tuple")
            idx = [int(v) for v in explicit]
            if any(v < 0 for v in idx):
                raise ValueError(f"model_params.tsd_channel_indices must be >=0, got {idx}")
            return idx

        tsd_input_type = str(model_params.get("tsd_input_type", "td")).lower()
        if tsd_input_type == "td":
            return [0]
        if tsd_input_type == "sd":
            return [1, 2]
        if tsd_input_type == "tsd":
            return [0, 1, 2]
        raise ValueError(
            "model_params.tsd_input_type must be one of {'td','sd','tsd'} "
            f"or provide model_params.tsd_channel_indices, got {tsd_input_type}"
        )

    def _resolve_channel_stats(self, stats_cfg, name: str):
        if not isinstance(stats_cfg, (list, tuple)) or len(stats_cfg) == 0:
            raise ValueError(f"model_params.{name} must be a non-empty list/tuple")
        values = [float(v) for v in stats_cfg]
        selected_len = len(self.tsd_channel_indices)
        if len(values) == selected_len:
            return values
        max_idx = max(self.tsd_channel_indices)
        if len(values) > max_idx:
            return [values[idx] for idx in self.tsd_channel_indices]
        raise ValueError(
            f"model_params.{name} length={len(values)} is invalid for selected channels "
            f"indices={self.tsd_channel_indices}. Use either length={selected_len} "
            f"(selected order) or length>={max_idx + 1} (raw TSD order)."
        )

    def _select_tsd_channels(self, tsd):
        """
        Select configured channels from [B, T, C, H, W] TSD input.
        Optional preprocessing (configurable):
          1) Rescale SD channels (original indices 1,2) by tsd_sd_scale_factor.
          2) Optionally accumulate TD channel (original index 0) along time.
          3) Apply per-channel normalization: (x - mean) / (std + eps).
        """
        if tsd.dim() != 5:
            raise ValueError(f"Expected tsd shape [B,T,C,H,W], got {tuple(tsd.shape)}")
        c = tsd.shape[2]
        max_idx = max(self.tsd_channel_indices)
        if max_idx >= c:
            raise ValueError(
                f"TSD input has C={c}, but requested channel index {max_idx}. "
                f"indices={self.tsd_channel_indices}"
            )
        selected = tsd[:, :, self.tsd_channel_indices, :, :].contiguous()
        if self.tsd_td_accumulate:
            for pos, orig_idx in enumerate(self.tsd_channel_indices):
                if orig_idx == 0:
                    selected[:, :, pos, :, :] = torch.cumsum(selected[:, :, pos, :, :], dim=1)
        if self.tsd_sd_scale_factor != 1.0:
            for pos, orig_idx in enumerate(self.tsd_channel_indices):
                if orig_idx in (1, 2):
                    selected[:, :, pos, :, :] *= self.tsd_sd_scale_factor
        if self.tsd_apply_channel_norm:
            mean = torch.tensor(
                self.tsd_channel_norm_mean, device=selected.device, dtype=selected.dtype
            ).view(1, 1, -1, 1, 1)
            std = torch.tensor(
                self.tsd_channel_norm_std, device=selected.device, dtype=selected.dtype
            ).view(1, 1, -1, 1, 1)
            selected = (selected - mean) / (std + self.tsd_channel_norm_eps)
        return selected

    @staticmethod
    def _extract_raw_td_channel(tsd):
        """
        Extract original TD channel (index 0) from raw [B,T,C,H,W] input.
        Used by temporal metric; independent from model input channel selection.
        """
        if tsd.dim() != 5:
            raise ValueError(f"Expected tsd shape [B,T,C,H,W], got {tuple(tsd.shape)}")
        if tsd.shape[2] <= 0:
            raise ValueError(f"TSD input channel dim must be > 0, got shape={tuple(tsd.shape)}")
        return tsd[:, :, 0, :, :].contiguous()

    @staticmethod
    def preprocess_rgb_anchor(rgb_tensor):
        """
        对 RGB anchor frame 进行预处理：scale [0,255] + clamp + ImageNet 归一化
        
        Args:
            rgb_tensor: (B, C, H, W) 值范围 [0, 1]
        """
        # Scale to [0, 255] and clamp
        rgb_scaled = rgb_tensor * 255.0
        rgb_scaled = rgb_scaled.clamp(0, 255)
        
        # ImageNet 归一化 (对应 [0, 255] 输入)
        mean = torch.tensor([123.675, 116.28, 103.53], device=rgb_tensor.device, dtype=rgb_tensor.dtype)
        std = torch.tensor([58.395, 57.12, 57.375], device=rgb_tensor.device, dtype=rgb_tensor.dtype)
        
        return (rgb_scaled - mean.view(1, 3, 1, 1)) / std.view(1, 3, 1, 1)

    @staticmethod
    def preprocess_rgb_sequence(rgb_btchw):
        """
        对 RGB 序列进行与 anchor 一致的预处理：scale [0,255] + clamp + ImageNet 归一化

        Args:
            rgb_btchw: (B, T, C, H, W) 值范围 [0, 1]
        """
        if rgb_btchw.dim() != 5:
            raise ValueError(f"Expected rgb_btchw shape [B,T,C,H,W], got {tuple(rgb_btchw.shape)}")

        rgb_scaled = (rgb_btchw * 255.0).clamp(0, 255)
        mean = torch.tensor([123.675, 116.28, 103.53], device=rgb_btchw.device, dtype=rgb_btchw.dtype)
        std = torch.tensor([58.395, 57.12, 57.375], device=rgb_btchw.device, dtype=rgb_btchw.dtype)
        mean = mean.view(1, 1, 3, 1, 1)
        std = std.view(1, 1, 3, 1, 1)
        return (rgb_scaled - mean) / std

    def save_tsd_encoder(self, path: str):
        model_obj = self.model.module if hasattr(self.model, "module") else self.model
        torch.save(model_obj.tsd_encoder.state_dict(), path)

    def save_checkpoint(self, path: str, epoch: int, best_val_loss: float):
        if self.local_rank != 0:
            return
        torch.save(
            {
                "epoch": epoch,
                "state_dict": self.model.module.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "best_val_loss": best_val_loss,
                "config": self.config,
            },
            path,
        )

    def load_checkpoint(self, path: str):
        if self.local_rank == 0:
            self.logger.info(f"Loading checkpoint from {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
        self.model.module.load_state_dict(state_dict, strict=False)

        start_epoch, best_val_loss = 0, float("inf")
        if isinstance(checkpoint, dict):
            if "optimizer" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["optimizer"])
            if "epoch" in checkpoint:
                start_epoch = int(checkpoint["epoch"]) + 1
            best_val_loss = checkpoint.get("best_val_loss", float("inf"))
        return start_epoch, best_val_loss

    def load_pretrained_init(self, path: str):
        if not os.path.exists(path):
            raise FileNotFoundError(f"pretrained_init_path not found: {path}")
        checkpoint = torch.load(path, map_location=self.device, weights_only=True)
        state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint

        model_obj = self.model.module if hasattr(self.model, "module") else self.model
        model_state = model_obj.state_dict()
        compatible = {}
        for k, v in state_dict.items():
            if k in model_state and model_state[k].shape == v.shape:
                compatible[k] = v

        missing, unexpected = model_obj.load_state_dict(compatible, strict=False)
        if self.local_rank == 0:
            msg = (
                f"Loaded init weights from {path}: "
                f"compatible={len(compatible)}, "
                f"missing_after_load={len(missing)}, unexpected={len(unexpected)}"
            )
            if self.logger is not None:
                self.logger.info(msg)
            else:
                print(msg)

    @staticmethod
    def _set_requires_grad(module, requires_grad: bool):
        for p in module.parameters():
            p.requires_grad = requires_grad

    def _module_group_map(self):
        model_obj = self.model.module if hasattr(self.model, "module") else self.model
        group_map = {
            "tsd_encoder": [model_obj.tsd_encoder],
            "cross_attention": [
                model_obj.cross_attn,
                model_obj.cross_attn_q_norm,
                model_obj.cross_attn_kv_norm,
                model_obj.cross_attn_out_norm,
            ],
            "student_head": [model_obj.student_head],
        }
        if hasattr(model_obj, "student_cop") and model_obj.student_cop is not None:
            group_map["student_cop"] = [model_obj.student_cop]
        return group_map

    def _freeze_groups(self, group_names):
        group_map = self._module_group_map()
        unknown = []
        for name in group_names:
            modules = group_map.get(name, None)
            if modules is None:
                unknown.append(name)
                continue
            for m in modules:
                self._set_requires_grad(m, False)
        return unknown

    def _apply_freeze_policy(self, epoch: int, cfg):
        """
        A simple, explicit freeze policy:
        - All student groups are trainable by default every epoch.
        - Then apply warmup freeze groups for first N epochs.
        - Then apply always-freeze groups.
        """
        group_map = self._module_group_map()
        for _, modules in group_map.items():
            for m in modules:
                self._set_requires_grad(m, True)

        warmup_epochs = int(cfg.get("freeze_warmup_epochs", cfg.get("head_warmup_epochs", 0)))
        warmup_groups = list(cfg.get("freeze_warmup_groups", ["tsd_encoder", "cross_attention"]))
        always_groups = list(cfg.get("freeze_always_groups", []))

        unknown_warmup, unknown_always = [], []
        active_groups = []
        if epoch < warmup_epochs:
            unknown_warmup = self._freeze_groups(warmup_groups)
            active_groups.extend(warmup_groups)

        unknown_always = self._freeze_groups(always_groups)
        active_groups.extend(always_groups)

        return {
            "warmup_epochs": warmup_epochs,
            "active_frozen_groups": sorted(set(active_groups)),
            "unknown_groups": sorted(set(unknown_warmup + unknown_always)),
        }

    def _rebuild_train_val_loaders(self, train_batch_size: int, val_batch_size: int, num_workers: int):
        if train_batch_size <= 0 or val_batch_size <= 0:
            raise ValueError(
                f"batch_size must be positive, got train_batch_size={train_batch_size}, val_batch_size={val_batch_size}"
            )
        if num_workers < 0:
            raise ValueError(f"num_workers must be >= 0, got {num_workers}")

        self.train_sampler = torch.utils.data.distributed.DistributedSampler(self.train_dataset)
        self.val_sampler = torch.utils.data.distributed.DistributedSampler(self.val_dataset)
        self.train_loader = DataLoader(
            self.train_dataset,
            batch_size=train_batch_size,
            sampler=self.train_sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None,
            generator=self.train_data_generator,
        )
        self.val_loader = DataLoader(
            self.val_dataset,
            batch_size=val_batch_size,
            sampler=self.val_sampler,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=True if num_workers > 0 else False,
            prefetch_factor=2 if num_workers > 0 else None,
            generator=self.val_data_generator,
        )
        self.current_train_batch_size = train_batch_size
        self.current_val_batch_size = val_batch_size
        self.current_num_workers = num_workers

    @staticmethod
    def _set_optimizer_lr(optimizer, lr: float):
        for param_group in optimizer.param_groups:
            param_group["lr"] = lr

    @staticmethod
    def _safe_stage_name(stage_name: str):
        return "".join(ch if (ch.isalnum() or ch in {"-", "_"}) else "_" for ch in stage_name)

    def _extract_selection_metrics(self, depth_metrics):
        if not isinstance(depth_metrics, dict):
            return None
        selected = {}
        for metric_name in self.METRIC_BEST_RULES.keys():
            if metric_name not in depth_metrics:
                return None
            value = depth_metrics[metric_name]
            try:
                selected[metric_name] = float(value)
            except (TypeError, ValueError):
                return None
        return selected

    def _count_non_worse_metrics(self, current_metrics, ref_metrics, eps: float = 1e-12):
        non_worse = 0
        total = len(self.METRIC_BEST_RULES)
        for metric_name, rule in self.METRIC_BEST_RULES.items():
            cur = float(current_metrics[metric_name])
            ref = float(ref_metrics[metric_name])
            if rule == "lower":
                if cur <= ref + eps:
                    non_worse += 1
            else:
                if cur + eps >= ref:
                    non_worse += 1
        required = (total + 1) // 2  # At least half; for 9 metrics this is 5.
        return non_worse, required

    def _parse_stage_schedule(self, cfg):
        stages_cfg = cfg.get("stages", None)
        if not stages_cfg:
            return []
        if not isinstance(stages_cfg, (list, tuple)):
            raise ValueError("training.stages must be a list when provided")

        stages = []
        for idx, stage in enumerate(stages_cfg):
            if not isinstance(stage, dict):
                raise ValueError(f"training.stages[{idx}] must be a dict")
            if "start_epoch" not in stage or "end_epoch" not in stage:
                raise ValueError(
                    f"training.stages[{idx}] must contain both start_epoch and end_epoch"
                )
            start_epoch = int(stage["start_epoch"])
            end_epoch = int(stage["end_epoch"])
            if end_epoch < start_epoch:
                raise ValueError(
                    f"training.stages[{idx}] has end_epoch < start_epoch: {start_epoch}>{end_epoch}"
                )
            stage_copy = dict(stage)
            stage_copy["start_epoch"] = start_epoch
            stage_copy["end_epoch"] = end_epoch
            stage_copy["name"] = str(stage_copy.get("name", f"stage_{idx}"))
            stages.append(stage_copy)

        stages.sort(key=lambda x: x["start_epoch"])
        for idx in range(1, len(stages)):
            prev = stages[idx - 1]
            cur = stages[idx]
            if cur["start_epoch"] <= prev["end_epoch"]:
                raise ValueError(
                    "training.stages cannot overlap: "
                    f"{prev['name']}[{prev['start_epoch']},{prev['end_epoch']}] and "
                    f"{cur['name']}[{cur['start_epoch']},{cur['end_epoch']}]"
                )
        return stages

    @staticmethod
    def _get_stage_cfg_for_epoch(epoch: int, stage_schedule):
        for stage in stage_schedule:
            if stage["start_epoch"] <= epoch <= stage["end_epoch"]:
                return stage
        return None

    @staticmethod
    def _compose_runtime_cfg(base_cfg, stage_cfg):
        runtime_cfg = dict(base_cfg)
        if stage_cfg is None:
            return runtime_cfg
        for k, v in stage_cfg.items():
            if k in {"name", "start_epoch", "end_epoch", "description"}:
                continue
            runtime_cfg[k] = v
        return runtime_cfg

    @staticmethod
    def _resize_btchw(x, size_hw):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)
        h2, w2 = x.shape[-2:]
        x = x.view(b, t, c, h2, w2)
        return x

    @staticmethod
    def _resize_bchw(x, size_hw):
        b, c, h, w = x.shape
        x = F.interpolate(x, size=size_hw, mode="bilinear", align_corners=False)
        return x

    @staticmethod
    def _center_crop_btchw(x, crop_h, crop_w):
        _, _, _, h, w = x.shape
        top = (h - crop_h) // 2
        left = (w - crop_w) // 2
        return x[:, :, :, top : top + crop_h, left : left + crop_w]

    @staticmethod
    def _crop_btchw_with_offset(x, top, left, crop_h, crop_w):
        return x[:, :, :, top : top + crop_h, left : left + crop_w]

    @staticmethod
    def _center_crop_bchw(x, crop_h, crop_w):
        _, _, h, w = x.shape
        top = (h - crop_h) // 2
        left = (w - crop_w) // 2
        return x[:, :, top : top + crop_h, left : left + crop_w]

    @staticmethod
    def _crop_bchw_with_offset(x, top, left, crop_h, crop_w):
        return x[:, :, top : top + crop_h, left : left + crop_w]

    @staticmethod
    def _pad_bchw_to_multiple(x, multiple: int):
        _, _, h, w = x.shape
        target_h = ((h + multiple - 1) // multiple) * multiple
        target_w = ((w + multiple - 1) // multiple) * multiple
        pad_h = target_h - h
        pad_w = target_w - w
        if pad_h == 0 and pad_w == 0:
            return x
        return F.pad(x, (0, pad_w, 0, pad_h))

    @staticmethod
    def _pad_btchw_to_multiple(x, multiple: int):
        b, t, c, h, w = x.shape
        x = x.view(b * t, c, h, w)
        x = Trainer._pad_bchw_to_multiple(x, multiple)
        h2, w2 = x.shape[-2:]
        return x.view(b, t, c, h2, w2)

    @staticmethod
    def _resolve_train_crop_shape(
        cfg, resize_h, resize_w, patch_multiple, default_crop_sizes, generator=None
    ):
        """
        Resolve training crop size with backward-compatible behavior.
        Priority:
          1) train_crop_mode in {"full","none","resize_only"} -> no crop after resize.
          2) Explicit train_crop_h/train_crop_w -> rectangular crop.
          3) Legacy square random crop from crop_sizes.
        """
        mode = str(cfg.get("train_crop_mode", "square")).lower()
        patch_multiple = max(1, int(patch_multiple))
        resize_h = int(resize_h)
        resize_w = int(resize_w)

        if mode in {"full", "none", "resize_only"}:
            return resize_h, resize_w, mode

        train_crop_h = cfg.get("train_crop_h", None)
        train_crop_w = cfg.get("train_crop_w", None)
        if train_crop_h is not None and train_crop_w is not None:
            crop_h = int(train_crop_h)
            crop_w = int(train_crop_w)
            crop_h = max(patch_multiple, crop_h - (crop_h % patch_multiple))
            crop_w = max(patch_multiple, crop_w - (crop_w % patch_multiple))
            crop_h = min(crop_h, resize_h)
            crop_w = min(crop_w, resize_w)
            return crop_h, crop_w, "rect"

        crop_sizes = cfg.get("crop_sizes", default_crop_sizes)
        crop_sizes = sorted(
            set(max(patch_multiple, int(v) - (int(v) % patch_multiple)) for v in crop_sizes)
        )
        valid = [s for s in crop_sizes if s <= resize_h and s <= resize_w]
        crop_size = (
            valid[torch.randint(0, len(valid), (1,), generator=generator).item()]
            if valid
            else min(resize_h, resize_w)
        )
        return crop_size, crop_size, "square"

    @staticmethod
    def cosine_l2_loss(student_feats, teacher_feats):
        s = F.normalize(student_feats, p=2, dim=1, eps=1e-8)
        t = F.normalize(teacher_feats, p=2, dim=1, eps=1e-8)
        return 1 - (s * t).sum(dim=1).mean()

    def info_nce_loss(self, student_feats, teacher_feats, temperature=0.1, num_samples=1024, batch_size=None, seq_len=None):
        def _sampled_nce(s_map, t_map):
            bsz, _, h, w = s_map.shape
            total = h * w
            num = min(num_samples, total)
            idx = torch.randperm(total, device=s_map.device)[:num]
            ys, xs = (idx // w).long(), (idx % w).long()
            s_pos = F.normalize(s_map[:, :, ys, xs].permute(2, 0, 1).contiguous(), dim=2)
            t_pos = F.normalize(t_map[:, :, ys, xs].permute(2, 0, 1).contiguous(), dim=2)
            logits = torch.einsum("kbc,kdc->kbd", s_pos, t_pos) / temperature
            labels = torch.arange(bsz, device=logits.device).repeat(num)
            return F.cross_entropy(logits.reshape(num * bsz, bsz), labels)

        if batch_size is not None and seq_len is not None:
            bsz, tlen = int(batch_size), int(seq_len)
            c, h, w = student_feats.shape[1:]
            s = student_feats.view(bsz, tlen, c, h, w)
            t = teacher_feats.view(bsz, tlen, c, h, w)
            loss = 0.0
            for ti in range(tlen):
                loss = loss + _sampled_nce(s[:, ti], t[:, ti])
            return loss / max(tlen, 1)
        return _sampled_nce(student_feats, teacher_feats)

    @staticmethod
    def _match_spatial(src, tgt):
        if src.shape[-2:] == tgt.shape[-2:]:
            return src, tgt
        tgt = F.interpolate(tgt, size=src.shape[-2:], mode="bilinear", align_corners=False)
        return src, tgt

    def _temporal_head_state_loss(self, stu_states, tea_states, mode="mse"):
        if not isinstance(stu_states, (list, tuple)) or not isinstance(tea_states, (list, tuple)):
            return torch.tensor(0.0, device=self.device)
        loss = 0.0
        valid = 0
        for s, t in zip(stu_states, tea_states):
            if not isinstance(s, torch.Tensor) or not isinstance(t, torch.Tensor):
                continue
            if s.shape != t.shape:
                # Hidden states are expected same shape; skip mismatched states safely.
                continue
            if mode == "cos":
                s_norm = F.normalize(s, dim=1, eps=1e-8)
                t_norm = F.normalize(t, dim=1, eps=1e-8)
                loss = loss + (1.0 - (s_norm * t_norm).sum(dim=1).mean())
            else:
                loss = loss + F.mse_loss(s, t)
            valid += 1
        if valid == 0:
            return torch.tensor(0.0, device=self.device)
        return loss / valid

    def _temporal_feature_mse_loss(self, stu_feats, tea_feats):
        if not isinstance(stu_feats, (list, tuple)) or not isinstance(tea_feats, (list, tuple)):
            return torch.tensor(0.0, device=self.device)
        loss = 0.0
        valid = 0
        for s, t in zip(stu_feats, tea_feats):
            if not isinstance(s, torch.Tensor) or not isinstance(t, torch.Tensor):
                continue
            s, t = self._match_spatial(s, t)
            loss = loss + F.mse_loss(s, t)
            valid += 1
        if valid == 0:
            return torch.tensor(0.0, device=self.device)
        return loss / valid

    def _temporal_feature_cosine_loss(self, stu_feats, tea_feats):
        if not isinstance(stu_feats, (list, tuple)) or not isinstance(tea_feats, (list, tuple)):
            return torch.tensor(0.0, device=self.device)
        loss = 0.0
        valid = 0
        for s, t in zip(stu_feats, tea_feats):
            if not isinstance(s, torch.Tensor) or not isinstance(t, torch.Tensor):
                continue
            s, t = self._match_spatial(s, t)
            loss = loss + self.cosine_l2_loss(s, t)
            valid += 1
        if valid == 0:
            return torch.tensor(0.0, device=self.device)
        return loss / valid

    def depth_loss(self, pred_depth, gt_depth):
        """
        Relative-depth supervision against the VDA teacher.

        ``zscore_mse`` preserves the released experiment's original behavior;
        ``silog`` follows the loss named in the paper recipe.
        """
        # 只在有效区域计算loss（忽略teacher depth为0的位置）
        valid_mask = gt_depth > 1e-4
        if valid_mask.sum() == 0:
            return {"silog": torch.tensor(0.0, device=pred_depth.device),
                    "l1": torch.tensor(0.0, device=pred_depth.device)}
        
        pred_valid = pred_depth[valid_mask]
        tea_valid = gt_depth[valid_mask]
        
        if self.teacher_depth_loss_type == "silog":
            log_diff = torch.log(pred_valid.clamp_min(1e-6)) - torch.log(tea_valid.clamp_min(1e-6))
            rel_loss = torch.mean(log_diff.square()) - torch.mean(log_diff).square()
        else:
            pred_mean, pred_std = pred_valid.mean(), pred_valid.std()
            tea_mean, tea_std = tea_valid.mean(), tea_valid.std()
            pred_norm = (pred_valid - pred_mean) / (pred_std + 1e-6)
            tea_norm = (tea_valid - tea_mean) / (tea_std + 1e-6)
            rel_loss = F.mse_loss(pred_norm, tea_norm)
        l1_loss = F.l1_loss(pred_valid, tea_valid)

        return {"silog": rel_loss, "l1": l1_loss}

    @staticmethod
    def _reshape_depth_to_bt_hw(depth: torch.Tensor, bsz: int, tlen: int):
        if depth.dim() == 4 and depth.shape[0] == bsz and depth.shape[1] == tlen:
            return depth
        if depth.dim() == 4 and depth.shape[0] == bsz * tlen and depth.shape[1] == 1:
            return depth.squeeze(1).view(bsz, tlen, depth.shape[-2], depth.shape[-1]).contiguous()
        if depth.dim() == 3 and depth.shape[0] == bsz * tlen:
            return depth.view(bsz, tlen, depth.shape[-2], depth.shape[-1]).contiguous()
        raise ValueError(
            "Unsupported depth shape for real GT loss: "
            f"{tuple(depth.shape)} with bsz={bsz}, tlen={tlen}"
        )

    def _gt_depth_to_student_domain(self, gt_depth: torch.Tensor):
        gt_depth = torch.nan_to_num(gt_depth, nan=0.0, posinf=0.0, neginf=0.0)
        gt_depth = torch.clamp(gt_depth, min=self.real_gt_min_depth, max=self.real_gt_max_depth)
        if self.student_depth_representation == "disparity":
            return 1.0 / torch.clamp(gt_depth, min=self.depth_eps)
        return torch.clamp(gt_depth, min=self.depth_eps)

    def _prediction_to_student_domain(self, prediction: torch.Tensor):
        prediction = torch.nan_to_num(prediction, nan=0.0, posinf=0.0, neginf=0.0)
        return torch.clamp(prediction, min=self.depth_eps)

    def _compute_real_gt_losses(
        self,
        pred_depth,
        sparse_depth_gt,
        valid_depth_mask,
        bsz: int,
        tlen: int,
        enable_grad: bool = False,
    ):
        zero = pred_depth.new_tensor(0.0)
        if sparse_depth_gt is None or valid_depth_mask is None:
            return {"silog": zero, "l1": zero, "grad": zero, "valid_pixels": zero}

        pred_bt = self._reshape_depth_to_bt_hw(pred_depth, bsz, tlen)
        if sparse_depth_gt.dim() == 5 and sparse_depth_gt.shape[2] == 1:
            gt_bt = sparse_depth_gt.squeeze(2).contiguous()
        elif sparse_depth_gt.dim() == 4:
            gt_bt = sparse_depth_gt.contiguous()
        else:
            raise ValueError(
                "Expected sparse_depth_gt shape [B,T,1,H,W] or [B,T,H,W], got "
                f"{tuple(sparse_depth_gt.shape)}"
            )

        if gt_bt.shape[-2:] != pred_bt.shape[-2:]:
            gt_bt = F.interpolate(gt_bt.view(bsz * tlen, 1, gt_bt.shape[-2], gt_bt.shape[-1]), size=pred_bt.shape[-2:], mode="bilinear", align_corners=False)
            gt_bt = gt_bt.view(bsz, tlen, pred_bt.shape[-2], pred_bt.shape[-1]).contiguous()

        frame_mask = valid_depth_mask.bool().view(bsz, tlen, 1, 1)
        pixel_mask = (
            frame_mask
            & torch.isfinite(gt_bt)
            & (gt_bt > self.real_gt_min_depth)
            & (gt_bt < self.real_gt_max_depth)
        )
        if not pixel_mask.any():
            return {"silog": zero, "l1": zero, "grad": zero, "valid_pixels": zero}

        gt_bt = torch.clamp(gt_bt, min=self.real_gt_min_depth, max=self.real_gt_max_depth)

        pred_sup = self._prediction_to_student_domain(pred_bt)
        gt_sup = self._gt_depth_to_student_domain(gt_bt)

        valid_mask = pixel_mask & torch.isfinite(pred_sup) & torch.isfinite(gt_sup)
        
        if self.student_depth_representation == "disparity":
            valid_mask = valid_mask & (pred_sup > self.depth_eps) & (gt_sup > self.depth_eps)
            
        if self.real_gt_loss_domain == "log":
            if not valid_mask.any():
                return {"silog": zero, "l1": zero, "grad": zero, "valid_pixels": zero}
            pred_use = torch.log(torch.clamp(pred_sup, min=self.depth_eps))
            gt_use = torch.log(torch.clamp(gt_sup, min=self.depth_eps))
        else:
            if not valid_mask.any():
                return {"silog": zero, "l1": zero, "grad": zero, "valid_pixels": zero}
            pred_use = pred_sup
            gt_use = gt_sup

        pred_valid = pred_use[valid_mask]
        gt_valid = gt_use[valid_mask]
        diff = pred_valid - gt_valid
        
        # Trimmed SILog or Trimmed L2 (depending on domain)
        discard_ratio = float(self.config.get("training", {}).get("real_gt_trim_ratio", 0.1))
        num_keep = int(diff.numel() * (1.0 - discard_ratio))
        num_keep = max(num_keep, 1)
        
        if num_keep < diff.numel():
            diff_abs = diff.abs()
            _, indices = torch.sort(diff_abs)
            valid_diff = diff[indices[:num_keep]]
            pred_valid_l1 = pred_valid[indices[:num_keep]]
            gt_valid_l1 = gt_valid[indices[:num_keep]]
        else:
            valid_diff = diff
            pred_valid_l1 = pred_valid
            gt_valid_l1 = gt_valid
            
        if self.real_gt_loss_domain == "log":
            # 只有在 log 域算出来的才是真正的 SILog
            main_loss = torch.mean(valid_diff ** 2) - (torch.mean(valid_diff) ** 2)
        else:
            # 如果是 linear 域，退化为普通的 Trimmed MSE (Scale-Invariant 在 linear 域没有像 log 那样优雅的代数解，通常直接用 MSE)
            # 或者你也可以实现一个线性域的 Scale-Invariant loss
            main_loss = torch.mean(valid_diff ** 2)
            
        l1_loss = F.l1_loss(pred_valid_l1, gt_valid_l1)
        
        grad_loss = zero
        if enable_grad:
            pred_map = pred_sup.view(bsz * tlen, 1, pred_sup.shape[-2], pred_sup.shape[-1]).contiguous()
            gt_map = gt_sup.view(bsz * tlen, 1, gt_sup.shape[-2], gt_sup.shape[-1]).contiguous()
            grad_mask = valid_mask.view(bsz * tlen, 1, valid_mask.shape[-2], valid_mask.shape[-1]).contiguous()
            grad_loss = self.depth_grad_loss(
                pred_map,
                gt_map,
                mask=grad_mask,
                domain=self.real_gt_loss_domain,
            )
        
        return {
            "silog": main_loss, # 这个名字保留了，但如果是 linear 其实是 trimmed mse
            "l1": l1_loss,
            "grad": grad_loss,
            "valid_pixels": valid_mask.float().sum(),
        }

    @staticmethod
    def _unpack_batch(batch):
        if not isinstance(batch, (list, tuple)):
            raise ValueError(f"Expected dataloader batch as tuple/list, got {type(batch)}")
        if len(batch) >= 5:
            tsd, cop_1, cop_sptial_gt, sparse_depth_gt, valid_depth_mask = batch[:5]
        elif len(batch) == 3:
            tsd, cop_1, cop_sptial_gt = batch
            sparse_depth_gt, valid_depth_mask = None, None
        else:
            raise ValueError(f"Unexpected batch structure with {len(batch)} items")
        return tsd, cop_1, cop_sptial_gt, sparse_depth_gt, valid_depth_mask

    def _compute_losses(self, outputs, bsz, tlen, cfg, sparse_depth_gt=None, valid_depth_mask=None):
        tsd_feats = outputs["tsd_features"]
        vda_feats = outputs["vda_features"]

        enable_mse = bool(cfg.get("enable_mse", False))
        enable_cos = bool(cfg.get("enable_cos", False))
        enable_nce = bool(cfg.get("enable_nce", False))
        enable_depth = bool(cfg.get("enable_depth", True))
        enable_real_gt = bool(cfg.get("enable_real_gt_loss", self.enable_real_gt_loss))
        enable_real_gt_grad = bool(cfg.get("enable_real_gt_grad", self.enable_real_gt_grad))
        enable_depth_grad = bool(cfg.get("enable_depth_grad", False))
        enable_head_state = bool(cfg.get("enable_head_state", False))
        enable_temporal_feature_mse = bool(cfg.get("enable_temporal_feature_mse", cfg.get("enable_temporal_feats", False)))
        enable_temporal_feature_cos = bool(
            cfg.get("enable_temporal_feature_cos", cfg.get("enable_temporal_feats_cos", False))
        )

        w_mse = float(cfg.get("loss_weight_mse", 1.0))
        w_cos = float(cfg.get("loss_weight_cos", 1.0))
        w_nce = float(cfg.get("loss_weight_nce", 0.1))
        w_silog = float(cfg.get("loss_weight_silog", 1.0))
        w_l1 = float(cfg.get("loss_weight_l1", 1.0))
        w_real_gt_silog = float(cfg.get("loss_weight_real_gt_silog", cfg.get("loss_weight_gt_silog", 1.0)))
        w_real_gt_l1 = float(cfg.get("loss_weight_real_gt_l1", cfg.get("loss_weight_gt_l1", 0.5)))
        w_real_gt_grad = float(cfg.get("loss_weight_real_gt_grad", cfg.get("loss_weight_gt_msg", 0.0)))
        w_depth_grad = float(cfg.get("loss_weight_depth_grad", 1.0))
        w_head_state = float(cfg.get("loss_weight_head_state", 0.2))
        w_temporal_feature_mse = float(
            cfg.get("loss_weight_temporal_feature_mse", cfg.get("loss_weight_temporal_feats", 1.0))
        )
        w_temporal_feature_cos = float(
            cfg.get("loss_weight_temporal_feature_cos", cfg.get("loss_weight_temporal_feats_cos", 1.0))
        )
        nce_temp = float(cfg.get("nce_temperature", 0.1))
        nce_samples = int(cfg.get("nce_samples", 1024))
        head_state_mode = str(cfg.get("head_state_loss", "mse")).lower()
        depth_grad_domain = str(cfg.get("depth_grad_domain", self.depth_grad_domain)).lower()

        loss_mse, loss_cos, loss_nce = 0, 0, 0
        for f_tsd, f_vda in zip(tsd_feats, vda_feats):
            f_tsd, f_vda = self._match_spatial(f_tsd, f_vda)
            if enable_mse:
                loss_mse += F.mse_loss(f_tsd, f_vda)
            if enable_cos:
                loss_cos += self.cosine_l2_loss(f_tsd, f_vda)
            if enable_nce:
                loss_nce += self.info_nce_loss(
                    f_tsd,
                    f_vda,
                    temperature=nce_temp,
                    num_samples=nce_samples,
                    batch_size=bsz,
                    seq_len=tlen,
                )

        loss_depth_silog = torch.tensor(0.0, device=self.device)
        loss_depth_l1 = torch.tensor(0.0, device=self.device)
        loss_depth_grad = torch.tensor(0.0, device=self.device)
        loss_depth = torch.tensor(0.0, device=self.device)
        loss_real_gt_silog = torch.tensor(0.0, device=self.device)
        loss_real_gt_l1 = torch.tensor(0.0, device=self.device)
        loss_real_gt_grad = torch.tensor(0.0, device=self.device)
        loss_real_gt = torch.tensor(0.0, device=self.device)
        s_depth = outputs["student_depth"] if "student_depth" in outputs else None
        
        if enable_depth and "student_depth" in outputs and "teacher_depth" in outputs:
            t_depth = outputs["teacher_depth"]
            if s_depth.shape[-2:] != t_depth.shape[-2:]:
                t_depth = F.interpolate(t_depth, size=s_depth.shape[-2:], mode="bilinear", align_corners=False)
            depth_valid_mask = (
                (s_depth > 1e-4)
                & (t_depth > 1e-4)
                & torch.isfinite(s_depth)
                & torch.isfinite(t_depth)
            )
            depth_losses = self.depth_loss(s_depth, t_depth)
            loss_depth_silog = depth_losses["silog"]
            loss_depth_l1 = depth_losses["l1"]
            loss_depth = w_silog * loss_depth_silog + w_l1 * loss_depth_l1
            if enable_depth_grad:
                loss_depth_grad = self.depth_grad_loss(
                    s_depth,
                    t_depth,
                    mask=depth_valid_mask,
                    domain=depth_grad_domain,
                )
                loss_depth = loss_depth + (w_depth_grad * loss_depth_grad)

        if enable_real_gt and s_depth is not None:
            real_gt_losses = self._compute_real_gt_losses(
                s_depth,
                sparse_depth_gt=sparse_depth_gt,
                valid_depth_mask=valid_depth_mask,
                bsz=bsz,
                tlen=tlen,
                enable_grad=enable_real_gt_grad,
            )
            loss_real_gt_silog = real_gt_losses["silog"]
            loss_real_gt_l1 = real_gt_losses["l1"]
            loss_real_gt_grad = real_gt_losses["grad"]
            loss_real_gt = (
                w_real_gt_silog * loss_real_gt_silog
                + w_real_gt_l1 * loss_real_gt_l1
                + w_real_gt_grad * loss_real_gt_grad
            )

        loss_head_state = torch.tensor(0.0, device=self.device)
        if enable_head_state and "student_head_states" in outputs and "teacher_head_states" in outputs:
            loss_head_state = self._temporal_head_state_loss(
                outputs["student_head_states"],
                outputs["teacher_head_states"],
                mode=head_state_mode,
            )

        loss_temporal_feature_mse = torch.tensor(0.0, device=self.device)
        if (
            enable_temporal_feature_mse
            and "student_temporal_features" in outputs
            and "teacher_temporal_features" in outputs
        ):
            loss_temporal_feature_mse = self._temporal_feature_mse_loss(
                outputs["student_temporal_features"],
                outputs["teacher_temporal_features"],
            )

        loss_temporal_feature_cos = torch.tensor(0.0, device=self.device)
        if (
            enable_temporal_feature_cos
            and "student_temporal_features" in outputs
            and "teacher_temporal_features" in outputs
        ):
            loss_temporal_feature_cos = self._temporal_feature_cosine_loss(
                outputs["student_temporal_features"],
                outputs["teacher_temporal_features"],
            )

        weighted_mse = w_mse * loss_mse if enable_mse else torch.tensor(0.0, device=self.device)
        weighted_cos = w_cos * loss_cos if enable_cos else torch.tensor(0.0, device=self.device)
        weighted_nce = w_nce * loss_nce if enable_nce else torch.tensor(0.0, device=self.device)
        weighted_depth = loss_depth if enable_depth else torch.tensor(0.0, device=self.device)
        weighted_real_gt = loss_real_gt if enable_real_gt else torch.tensor(0.0, device=self.device)
        weighted_head_state = (
            w_head_state * loss_head_state if enable_head_state else torch.tensor(0.0, device=self.device)
        )
        weighted_temporal_feature_mse = (
            w_temporal_feature_mse * loss_temporal_feature_mse
            if enable_temporal_feature_mse
            else torch.tensor(0.0, device=self.device)
        )
        weighted_temporal_feature_cos = (
            w_temporal_feature_cos * loss_temporal_feature_cos
            if enable_temporal_feature_cos
            else torch.tensor(0.0, device=self.device)
        )

        total = 0
        if enable_mse:
            total += weighted_mse
        if enable_cos:
            total += weighted_cos
        if enable_nce:
            total += weighted_nce
        if enable_depth:
            total += weighted_depth
        if enable_real_gt:
            total += weighted_real_gt
        if enable_head_state:
            total += weighted_head_state
        if enable_temporal_feature_mse:
            total += weighted_temporal_feature_mse
        if enable_temporal_feature_cos:
            total += weighted_temporal_feature_cos
        return (
            total,
            loss_mse,
            loss_cos,
            loss_nce,
            loss_depth,
            loss_depth_silog,
            loss_depth_l1,
            loss_depth_grad,
            loss_real_gt,
            loss_real_gt_silog,
            loss_real_gt_l1,
            loss_real_gt_grad,
            loss_head_state,
            loss_temporal_feature_mse,
            loss_temporal_feature_cos,
            weighted_mse,
            weighted_cos,
            weighted_nce,
            weighted_depth,
            weighted_real_gt,
            weighted_head_state,
            weighted_temporal_feature_mse,
            weighted_temporal_feature_cos,
            enable_mse,
            enable_cos,
            enable_nce,
            enable_depth,
            enable_real_gt,
            enable_depth_grad,
            enable_head_state,
            enable_temporal_feature_mse,
            enable_temporal_feature_cos,
        )

    def train(self, num_epochs: int, validate_interval: int = 10, resume_path: str = None):
        base_cfg = self.config.get("training", {}) or {}
        stage_schedule = self._parse_stage_schedule(base_cfg)
        log_interval = int(base_cfg.get("log_interval", 10))
        log_interval = max(log_interval, 1)
        default_patch_multiple = int(base_cfg.get("patch_multiple", 14))
        default_crop_sizes = base_cfg.get("crop_sizes", [196, 224, 252, 280, 308])
        default_resize_h = int(base_cfg.get("resize_h", 320))
        default_resize_w = int(base_cfg.get("resize_w", 640))

        # Resume has highest priority: CLI arg -> config.resume_checkpoint_path
        if not resume_path:
            resume_path = base_cfg.get("resume_checkpoint_path", None)

        start_epoch, best_val_loss = 0, float("inf")
        if resume_path and os.path.exists(resume_path):
            start_epoch, best_val_loss = self.load_checkpoint(resume_path)
            if self.local_rank == 0:
                self.logger.info(f"Resume training from {resume_path}")

        active_stage_name = None
        stage_best_records = {}
        for epoch in range(start_epoch, num_epochs):
            stage_cfg = self._get_stage_cfg_for_epoch(epoch, stage_schedule)
            runtime_cfg = self._compose_runtime_cfg(base_cfg, stage_cfg)
            stage_name = stage_cfg["name"] if stage_cfg is not None else "default"
            stage_range = (
                f"[{stage_cfg['start_epoch']},{stage_cfg['end_epoch']}]"
                if stage_cfg is not None
                else "[-,-]"
            )
            stage_train_batch_size = int(runtime_cfg.get("batch_size", self.default_train_batch_size))
            stage_val_batch_size = int(runtime_cfg.get("val_batch_size", self.default_val_batch_size))
            stage_num_workers = int(runtime_cfg.get("num_workers", self.default_num_workers))
            stage_lr = float(runtime_cfg.get("learning_rate", self.config.get("learning_rate", 1e-5)))
            stage_validate_interval = max(1, int(runtime_cfg.get("validate_interval", validate_interval)))
            stage_patch_multiple = int(runtime_cfg.get("patch_multiple", default_patch_multiple))
            stage_resize_h = int(runtime_cfg.get("resize_h", default_resize_h))
            stage_resize_w = int(runtime_cfg.get("resize_w", default_resize_w))

            need_rebuild_loader = (
                self.train_loader is None
                or self.val_loader is None
                or stage_train_batch_size != self.current_train_batch_size
                or stage_val_batch_size != self.current_val_batch_size
                or stage_num_workers != self.current_num_workers
            )
            if need_rebuild_loader:
                self._rebuild_train_val_loaders(
                    train_batch_size=stage_train_batch_size,
                    val_batch_size=stage_val_batch_size,
                    num_workers=stage_num_workers,
                )
            self._set_optimizer_lr(self.optimizer, stage_lr)

            freeze_info = self._apply_freeze_policy(epoch, runtime_cfg)
            self.train_sampler.set_epoch(epoch)
            self.model.train()
            total_epoch_loss = 0.0

            if self.local_rank == 0:
                if stage_name != active_stage_name:
                    self.logger.info(
                        f"Stage switch -> {stage_name} {stage_range}: "
                        f"train_bs={stage_train_batch_size}, val_bs={stage_val_batch_size}, "
                        f"num_workers={stage_num_workers}, lr={stage_lr:.8f}, "
                        f"validate_interval={stage_validate_interval}, "
                        f"resize=({stage_resize_h},{stage_resize_w})"
                    )
                    active_stage_name = stage_name
                self.logger.info(
                    f"Epoch {epoch}: stage={stage_name}{stage_range}, "
                    f"frozen={freeze_info['active_frozen_groups']}, "
                    f"warmup_epochs={freeze_info['warmup_epochs']}, unknown={freeze_info['unknown_groups']}"
                )

            for batch_idx, batch in enumerate(self.train_loader):
                tsd, _cop_1, cop_sptial_gt, sparse_depth_gt, valid_depth_mask = self._unpack_batch(batch)
                tsd_raw = tsd.float().to(self.device)
                td_btchw = self._extract_raw_td_channel(tsd_raw).unsqueeze(2).contiguous()
                tsd = self._select_tsd_channels(tsd_raw)
                cop_sptial_gt = cop_sptial_gt.float().to(self.device)
                sparse_depth_gt = sparse_depth_gt.float().to(self.device) if sparse_depth_gt is not None else None
                valid_depth_mask = valid_depth_mask.bool().to(self.device) if valid_depth_mask is not None else None

                bsz, tlen = tsd.shape[:2]
                tsd = self._resize_btchw(tsd, (stage_resize_h, stage_resize_w))
                td_btchw = self._resize_btchw(td_btchw, (stage_resize_h, stage_resize_w))
                cop_sptial_gt = self._resize_btchw(cop_sptial_gt, (stage_resize_h, stage_resize_w))
                if sparse_depth_gt is not None:
                    sparse_depth_gt = self._resize_btchw(sparse_depth_gt, (stage_resize_h, stage_resize_w))

                anchor_source = str(runtime_cfg.get("anchor_source", "cop_spatial_gt_frame0")).lower()
                if anchor_source in {"batch_cop1", "cop1", "from_batch"}:
                    cop_1 = _cop_1.float().to(self.device)
                    cop_1 = self._resize_bchw(cop_1, (stage_resize_h, stage_resize_w))
                    cop_1 = self.preprocess_rgb_anchor(cop_1)
                    anchor_seq = cop_1.unsqueeze(1).expand(-1, tlen, -1, -1, -1).contiguous()
                else:
                    # Default/legacy: use frame-0 of cop_spatial_gt as the anchor RGB frame.
                    cop_1 = cop_sptial_gt[:, 0].contiguous()
                    cop_1 = self.preprocess_rgb_anchor(cop_1)
                    anchor_seq = cop_1.unsqueeze(1).expand(-1, tlen, -1, -1, -1).contiguous()

                crop_h, crop_w, crop_mode = self._resolve_train_crop_shape(
                    runtime_cfg,
                    resize_h=stage_resize_h,
                    resize_w=stage_resize_w,
                    patch_multiple=stage_patch_multiple,
                    default_crop_sizes=default_crop_sizes,
                    generator=self.crop_generator,
                )
                if self.local_rank == 0 and batch_idx == 0:
                    self.logger.info(
                        f"Epoch {epoch} crop policy: mode={crop_mode}, crop=({crop_h},{crop_w})"
                    )
                top = torch.randint(
                    0,
                    stage_resize_h - crop_h + 1,
                    (1,),
                    generator=self.crop_generator,
                ).item()
                left = torch.randint(
                    0,
                    stage_resize_w - crop_w + 1,
                    (1,),
                    generator=self.crop_generator,
                ).item()
                tsd = self._crop_btchw_with_offset(tsd, top, left, crop_h, crop_w)
                td_btchw = self._crop_btchw_with_offset(td_btchw, top, left, crop_h, crop_w)
                if anchor_source in {"batch_cop1", "cop1", "from_batch"}:
                    cop_1 = self._crop_bchw_with_offset(cop_1, top, left, crop_h, crop_w)
                anchor_seq = self._crop_btchw_with_offset(anchor_seq, top, left, crop_h, crop_w)
                cop_sptial_gt = self._crop_btchw_with_offset(cop_sptial_gt, top, left, crop_h, crop_w)
                if sparse_depth_gt is not None:
                    sparse_depth_gt = self._crop_btchw_with_offset(sparse_depth_gt, top, left, crop_h, crop_w)

                # Keep student/teacher inputs robust to non-divisible crop sizes.
                tsd = self._pad_btchw_to_multiple(tsd, stage_patch_multiple)
                td_btchw = self._pad_btchw_to_multiple(td_btchw, stage_patch_multiple)
                anchor_seq = self._pad_btchw_to_multiple(anchor_seq, stage_patch_multiple)
                cop_sptial_gt = self._pad_btchw_to_multiple(cop_sptial_gt, stage_patch_multiple)
                if sparse_depth_gt is not None:
                    sparse_depth_gt = self._pad_btchw_to_multiple(sparse_depth_gt, stage_patch_multiple)
                if anchor_source in {"batch_cop1", "cop1", "from_batch"}:
                    cop_1 = self._pad_bchw_to_multiple(cop_1, stage_patch_multiple)

                self.optimizer.zero_grad()
                # Three-branch interface:
                # - student_aop: tsd
                # - student_cop: anchor_seq
                # - teacher_gt: teacher_rgb
                teacher_rgb = self.preprocess_rgb_sequence(cop_sptial_gt)
                outputs = self.model(
                    tsd,
                    student_cop_btchw=anchor_seq,
                    teacher_gt_btchw=teacher_rgb,
                    td_btchw=td_btchw,
                )
                sparse_meta = outputs.get("sparse_attention_meta", {})
                (
                    loss,
                    loss_mse,
                    loss_cos,
                    loss_nce,
                    loss_depth,
                    loss_depth_silog,
                    loss_depth_l1,
                    loss_depth_grad,
                    loss_real_gt,
                    loss_real_gt_silog,
                    loss_real_gt_l1,
                    loss_real_gt_grad,
                    loss_head_state,
                    loss_temporal_feature_mse,
                    loss_temporal_feature_cos,
                    weighted_mse,
                    weighted_cos,
                    weighted_nce,
                    weighted_depth,
                    weighted_real_gt,
                    weighted_head_state,
                    weighted_temporal_feature_mse,
                    weighted_temporal_feature_cos,
                    en_mse,
                    en_cos,
                    en_nce,
                    en_depth,
                    en_real_gt,
                    en_depth_grad,
                    en_head_state,
                    en_temporal_feature_mse,
                    en_temporal_feature_cos,
                ) = self._compute_losses(
                    outputs, 
                    bsz, 
                    tlen, 
                    runtime_cfg,
                    sparse_depth_gt=sparse_depth_gt,
                    valid_depth_mask=valid_depth_mask,
                )
                loss.backward()
                self.optimizer.step()
                total_epoch_loss += float(loss.item())

                if self.local_rank == 0 and (batch_idx + 1) % log_interval == 0:
                    step = epoch * len(self.train_loader) + batch_idx
                    self.writer.add_scalar("Loss/total", float(loss.item()), step)
                    if en_mse:
                        self.writer.add_scalar("Loss/mse", float(loss_mse.item()), step)
                        self.writer.add_scalar("LossWeighted/mse", float(weighted_mse.item()), step)
                    if en_cos:
                        self.writer.add_scalar("Loss/cos", float(loss_cos.item()), step)
                        self.writer.add_scalar("LossWeighted/cos", float(weighted_cos.item()), step)
                    if en_nce:
                        self.writer.add_scalar("Loss/info_nce", float(loss_nce.item()), step)
                        self.writer.add_scalar("LossWeighted/info_nce", float(weighted_nce.item()), step)
                    if en_depth:
                        self.writer.add_scalar("Loss/depth_silog", float(loss_depth_silog.item()), step)
                        self.writer.add_scalar("Loss/depth_l1", float(loss_depth_l1.item()), step)
                        if en_depth_grad:
                            self.writer.add_scalar("Loss/depth_grad", float(loss_depth_grad.item()), step)
                        self.writer.add_scalar("LossWeighted/depth", float(weighted_depth.item()), step)
                    if en_real_gt:
                        self.writer.add_scalar("Loss/real_gt_silog", float(loss_real_gt_silog.item()), step)
                        self.writer.add_scalar("Loss/real_gt_l1", float(loss_real_gt_l1.item()), step)
                        self.writer.add_scalar("Loss/real_gt_grad", float(loss_real_gt_grad.item()), step)
                        self.writer.add_scalar("LossWeighted/real_gt", float(weighted_real_gt.item()), step)
                    if en_head_state:
                        self.writer.add_scalar("Loss/head_state", float(loss_head_state.item()), step)
                        self.writer.add_scalar("LossWeighted/head_state", float(weighted_head_state.item()), step)
                    if en_temporal_feature_mse:
                        self.writer.add_scalar("Loss/temporal_feature_mse", float(loss_temporal_feature_mse.item()), step)
                        self.writer.add_scalar(
                            "LossWeighted/temporal_feature_mse",
                            float(weighted_temporal_feature_mse.item()),
                            step,
                        )
                    if en_temporal_feature_cos:
                        self.writer.add_scalar("Loss/temporal_feature_cos", float(loss_temporal_feature_cos.item()), step)
                        self.writer.add_scalar(
                            "LossWeighted/temporal_feature_cos",
                            float(weighted_temporal_feature_cos.item()),
                            step,
                        )
                    if isinstance(sparse_meta, dict) and sparse_meta:
                        sparse_values = []
                        for k in sorted(sparse_meta.keys()):
                            v = float(sparse_meta[k])
                            self.writer.add_scalar(f"SparseAttention/{k}", v, step)
                            sparse_values.append(v)
                        self.writer.add_scalar(
                            "SparseAttention/active_ratio_mean",
                            float(sum(sparse_values) / max(len(sparse_values), 1)),
                            step,
                        )

                    log_items = [f"Loss={loss.item():.4f}"]
                    if en_mse:
                        log_items.append(f"mse={loss_mse.item():.4f} (w={weighted_mse.item():.4f})")
                    if en_cos:
                        log_items.append(f"cos={loss_cos.item():.4f} (w={weighted_cos.item():.4f})")
                    if en_nce:
                        log_items.append(f"nce={loss_nce.item():.4f} (w={weighted_nce.item():.4f})")
                    if en_depth:
                        depth_msg = f"silog={loss_depth_silog.item():.4f}, l1={loss_depth_l1.item():.4f}"
                        if en_depth_grad:
                            depth_msg += f", grad={loss_depth_grad.item():.4f}"
                        depth_msg += f" (w={weighted_depth.item():.4f})"
                        log_items.append(depth_msg)
                    if en_real_gt:
                        log_items.append(
                            f"real_gt=(silog={loss_real_gt_silog.item():.4f}, l1={loss_real_gt_l1.item():.4f}, "
                            f"grad={loss_real_gt_grad.item():.4f}) "
                            f"(w={weighted_real_gt.item():.4f})"
                        )
                    if en_head_state:
                        log_items.append(f"head={loss_head_state.item():.4f} (w={weighted_head_state.item():.4f})")
                    if en_temporal_feature_mse:
                        log_items.append(
                            f"temporal_feat_mse={loss_temporal_feature_mse.item():.4f} "
                            f"(w={weighted_temporal_feature_mse.item():.4f})"
                        )
                    if en_temporal_feature_cos:
                        log_items.append(
                            f"temporal_feat_cos={loss_temporal_feature_cos.item():.4f} "
                            f"(w={weighted_temporal_feature_cos.item():.4f})"
                        )
                    if isinstance(sparse_meta, dict) and sparse_meta:
                        sparse_levels = ", ".join(
                            f"{k.replace('level_', 'l').replace('_active_ratio', '')}={float(v):.3f}"
                            for k, v in sorted(sparse_meta.items())
                        )
                        mean_active = sum(float(v) for v in sparse_meta.values()) / max(len(sparse_meta), 1)
                        log_items.append(f"sparse_active_mean={mean_active:.3f} [{sparse_levels}]")
                    self.logger.info(f"Epoch [{epoch}/{num_epochs}] Iter [{batch_idx}] " + ", ".join(log_items))

            if self.local_rank == 0:
                self.writer.add_scalar("Loss/epoch_avg_total", total_epoch_loss / len(self.train_loader), epoch)
                latest_ckpt = os.path.join(self.ckpt_dir, "checkpoint_latest.pth")
                self.save_checkpoint(latest_ckpt, epoch, best_val_loss)

            if (epoch + 1) % stage_validate_interval == 0:
                val_loss, depth_metrics = self.validate(
                    epoch,
                    cfg_override=runtime_cfg,
                    stage_name=stage_name,
                    stage_range=stage_range,
                )
                if self.local_rank == 0:
                    current_selection_metrics = self._extract_selection_metrics(depth_metrics)
                    stage_record = stage_best_records.get(stage_name)
                    should_save_stage_best = False
                    save_reason = ""

                    if stage_record is None:
                        should_save_stage_best = True
                        save_reason = "first validation of this stage"
                    elif current_selection_metrics is None:
                        if self.logger is not None:
                            self.logger.warning(
                                f"Stage {stage_name}: selection metrics unavailable, "
                                "skip stage-best update this round."
                            )
                    else:
                        prev_metrics = stage_record.get("selection_metrics")
                        if prev_metrics is None:
                            should_save_stage_best = True
                            save_reason = "previous stage best has incomplete selection metrics"
                        else:
                            non_worse, required = self._count_non_worse_metrics(
                                current_selection_metrics, prev_metrics
                            )
                            if non_worse >= required:
                                should_save_stage_best = True
                                save_reason = (
                                    f"selection metrics non-worse count {non_worse}/{len(self.METRIC_BEST_RULES)} "
                                    f"(required >= {required})"
                                )
                            elif self.logger is not None:
                                self.logger.info(
                                    f"Stage {stage_name}: keep current stage best, "
                                    f"non-worse count {non_worse}/{len(self.METRIC_BEST_RULES)} "
                                    f"(required >= {required})."
                                )

                    if should_save_stage_best:
                        best_val_loss = val_loss
                        stage_best_records[stage_name] = {
                            "epoch": epoch,
                            "val_loss": float(val_loss),
                            "selection_metrics": current_selection_metrics,
                        }
                        safe_stage_name = self._safe_stage_name(stage_name)
                        self.save_checkpoint(
                            os.path.join(self.ckpt_dir, f"model_best_full_{safe_stage_name}.pth"),
                            epoch,
                            best_val_loss,
                        )
                        self.save_tsd_encoder(
                            os.path.join(self.ckpt_dir, f"tsd_model_best_{safe_stage_name}.pth")
                        )
                        # Keep legacy names pointing to the latest stage-best.
                        self.save_checkpoint(
                            os.path.join(self.ckpt_dir, "model_best_full.pth"),
                            epoch,
                            best_val_loss,
                        )
                        self.save_tsd_encoder(os.path.join(self.ckpt_dir, "tsd_model_best.pth"))
                        if self.logger is not None:
                            self.logger.info(
                                f"Stage {stage_name}: saved stage-best checkpoint at epoch {epoch} ({save_reason})."
                            )

    def validate(
        self,
        epoch: int = None,
        cfg_override: dict = None,
        stage_name: str = None,
        stage_range: str = None,
    ):
        self.model.eval()
        if cfg_override is not None:
            cfg = cfg_override
            stage_name = str(stage_name if stage_name is not None else "override")
            stage_range = str(stage_range if stage_range is not None else "[-,-]")
        else:
            base_cfg = self.config.get("training", {}) or {}
            stage_name = str(stage_name if stage_name is not None else "default")
            stage_range = str(stage_range if stage_range is not None else "[-,-]")
            if epoch is not None:
                stage_schedule = self._parse_stage_schedule(base_cfg)
                stage_cfg = self._get_stage_cfg_for_epoch(epoch, stage_schedule)
                if stage_cfg is not None:
                    stage_name = str(stage_cfg.get("name", "default"))
                    stage_range = f"[{stage_cfg['start_epoch']},{stage_cfg['end_epoch']}]"
                cfg = self._compose_runtime_cfg(base_cfg, stage_cfg)
            else:
                cfg = base_cfg
        val_log_interval = int(cfg.get("val_log_interval", 10))
        val_log_interval = max(val_log_interval, 1)
        patch_multiple = int(cfg.get("patch_multiple", 14))
        resize_h = int(cfg.get("resize_h", 320))
        resize_w = int(cfg.get("resize_w", 640))
        val_crop_h = int(cfg.get("val_crop_h", 308))
        val_crop_w = int(cfg.get("val_crop_w", 308))
        val_crop_h = max(patch_multiple, val_crop_h - (val_crop_h % patch_multiple))
        val_crop_w = max(patch_multiple, val_crop_w - (val_crop_w % patch_multiple))
        val_crop_h = min(val_crop_h, resize_h)
        val_crop_w = min(val_crop_w, resize_w)

        total_loss = 0.0
        depth_metrics = None
        metrics_dir = os.path.join(self.exp_dir, "validation_metric")
        if self.local_rank == 0:
            os.makedirs(metrics_dir, exist_ok=True)
            if self.logger is not None:
                self.logger.info(
                    f"Validation config: stage={stage_name}{stage_range}, "
                    f"anchor_source={str(cfg.get('anchor_source', 'cop_spatial_gt_frame0'))}"
                )

        with torch.no_grad():
            val_total_batches = len(self.val_loader)
            val_start_time = time.time()
            if self.local_rank == 0 and self.logger is not None:
                self.logger.info(
                    f"Validation started: epoch={epoch if epoch is not None else 'N/A'}, "
                    f"total_batches={val_total_batches}"
                )

            for batch_idx, batch in enumerate(self.val_loader):
                tsd, _cop_1, cop_sptial_gt, sparse_depth_gt, valid_depth_mask = self._unpack_batch(batch)
                tsd_raw = tsd.float().to(self.device)
                td_btchw = self._extract_raw_td_channel(tsd_raw).unsqueeze(2).contiguous()
                tsd = self._select_tsd_channels(tsd_raw)
                cop_sptial_gt = cop_sptial_gt.float().to(self.device)
                sparse_depth_gt = sparse_depth_gt.float().to(self.device) if sparse_depth_gt is not None else None
                valid_depth_mask = valid_depth_mask.bool().to(self.device) if valid_depth_mask is not None else None
                bsz, tlen = tsd.shape[:2]

                tsd = self._resize_btchw(tsd, (resize_h, resize_w))
                td_btchw = self._resize_btchw(td_btchw, (resize_h, resize_w))
                cop_sptial_gt = self._resize_btchw(cop_sptial_gt, (resize_h, resize_w))
                if sparse_depth_gt is not None:
                    sparse_depth_gt = self._resize_btchw(sparse_depth_gt, (resize_h, resize_w))
                anchor_source = str(cfg.get("anchor_source", "cop_spatial_gt_frame0")).lower()
                if anchor_source in {"batch_cop1", "cop1", "from_batch"}:
                    cop_1 = _cop_1.float().to(self.device)
                    cop_1 = self._resize_bchw(cop_1, (resize_h, resize_w))
                    cop_1 = self.preprocess_rgb_anchor(cop_1)
                    anchor_seq = cop_1.unsqueeze(1).expand(-1, tlen, -1, -1, -1).contiguous()
                else:
                    # Default/legacy: use frame-0 of cop_spatial_gt as the anchor RGB frame.
                    cop_1 = cop_sptial_gt[:, 0].contiguous()
                    cop_1 = self.preprocess_rgb_anchor(cop_1)
                    anchor_seq = cop_1.unsqueeze(1).expand(-1, tlen, -1, -1, -1).contiguous()
                tsd = self._center_crop_btchw(tsd, val_crop_h, val_crop_w)
                td_btchw = self._center_crop_btchw(td_btchw, val_crop_h, val_crop_w)
                if anchor_source in {"batch_cop1", "cop1", "from_batch"}:
                    cop_1 = self._center_crop_bchw(cop_1, val_crop_h, val_crop_w)
                anchor_seq = self._center_crop_btchw(anchor_seq, val_crop_h, val_crop_w)
                cop_sptial_gt = self._center_crop_btchw(cop_sptial_gt, val_crop_h, val_crop_w)
                if sparse_depth_gt is not None:
                    sparse_depth_gt = self._center_crop_btchw(sparse_depth_gt, val_crop_h, val_crop_w)

                # Keep validation robust when configured crop size is not divisible by patch size.
                tsd = self._pad_btchw_to_multiple(tsd, patch_multiple)
                td_btchw = self._pad_btchw_to_multiple(td_btchw, patch_multiple)
                anchor_seq = self._pad_btchw_to_multiple(anchor_seq, patch_multiple)
                cop_sptial_gt = self._pad_btchw_to_multiple(cop_sptial_gt, patch_multiple)
                if sparse_depth_gt is not None:
                    sparse_depth_gt = self._pad_btchw_to_multiple(sparse_depth_gt, patch_multiple)
                if anchor_source in {"batch_cop1", "cop1", "from_batch"}:
                    cop_1 = self._pad_bchw_to_multiple(cop_1, patch_multiple)

                teacher_rgb = self.preprocess_rgb_sequence(cop_sptial_gt)
                outputs = self.model(
                    tsd,
                    student_cop_btchw=anchor_seq,
                    teacher_gt_btchw=teacher_rgb,
                    td_btchw=td_btchw,
                )
                loss, *_ = self._compute_losses(
                    outputs, 
                    bsz, 
                    tlen, 
                    cfg,
                    sparse_depth_gt=sparse_depth_gt,
                    valid_depth_mask=valid_depth_mask,
                )
                total_loss += float(loss.item())

                if (
                    self.local_rank == 0
                    and self.logger is not None
                    and ((batch_idx + 1) % val_log_interval == 0 or (batch_idx + 1) == val_total_batches)
                ):
                    elapsed = time.time() - val_start_time
                    avg_sec = elapsed / (batch_idx + 1)
                    remain = max(val_total_batches - (batch_idx + 1), 0) * avg_sec
                    self.logger.info(
                        "Validation progress: "
                        f"{batch_idx + 1}/{val_total_batches} batches, "
                        f"elapsed={elapsed:.1f}s, eta={remain:.1f}s, "
                        f"avg_loss={total_loss / (batch_idx + 1):.6f}"
                    )

        val_loss = total_loss / len(self.val_loader)
        if self.local_rank == 0:
            self.logger.info(f"Validation Loss: {val_loss}")
            csv_path = os.path.join(metrics_dir, "depth_metrics.csv")
            write_header = not os.path.exists(csv_path)
            with open(csv_path, "a", newline="") as f:
                writer = csv.writer(f)
                if write_header:
                    writer.writerow(["epoch", "split", "metric", "value"])
                writer.writerow([epoch if epoch is not None else -1, "val", "val_loss", val_loss])

                if self.eval_metric_loader is not None:
                    self.logger.info(
                        "Validation depth metric evaluation started: "
                        f"align_method={self.eval_metric_align_method}"
                    )
                    depth_eval_start = time.time()
                    model_obj = self.model.module if hasattr(self.model, "module") else self.model
                    depth_metrics, depth_sample_count, _eval_summary = evaluate_depth_metrics(
                        model=model_obj,
                        val_loader=self.eval_metric_loader,
                        device=self.device,
                        align_method=self.eval_metric_align_method,
                        tsd_preprocess_fn=self._select_tsd_channels,
                        progress_log_interval=self.eval_metric_log_interval,
                        progress_log_fn=(self.logger.info if self.logger is not None else None),
                        anchor_source=str(cfg.get("anchor_source", "cop_spatial_gt_frame0")),
                        resize_h=resize_h,
                        resize_w=resize_w,
                        patch_multiple=patch_multiple,
                    )
                    self.logger.info(
                        "Validation depth metric evaluation finished: "
                        f"samples={depth_sample_count}, elapsed={time.time() - depth_eval_start:.1f}s"
                    )
                    self.logger.info(
                        "Validation Depth Metrics (test set): "
                        f"samples={depth_sample_count}, metrics={depth_metrics}"
                    )
                    for name, value in depth_metrics.items():
                        writer.writerow([epoch if epoch is not None else -1, "test", name, value])
                else:
                    self.logger.info(
                        "Validation depth metric evaluation skipped: eval_metric_loader is None"
                    )
            if self.writer is not None:
                self.writer.add_scalar("Val/loss", val_loss, epoch if epoch is not None else 0)
                if isinstance(depth_metrics, dict):
                    for k, v in depth_metrics.items():
                        self.writer.add_scalar(f"ValDepthTest/{k}", v, epoch if epoch is not None else 0)
        return val_loss, depth_metrics

    def close(self):
        if hasattr(self, "writer") and self.writer is not None:
            self.writer.close()
