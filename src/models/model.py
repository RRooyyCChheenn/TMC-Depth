import math
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

from .depth_anything_v2.dpt import DepthAnythingV2
from .video_depth_anything.dpt_temporal import DPTHeadTemporal
from .video_depth_anything.video_depth_stream import VideoDepthAnything


class TDConvNeXtBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.dwconv = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=True)
        self.norm = nn.BatchNorm2d(channels)
        self.pwconv1 = nn.Conv2d(channels, channels * 4, kernel_size=1, bias=True)
        self.act = nn.GELU()
        self.pwconv2 = nn.Conv2d(channels * 4, channels, kernel_size=1, bias=True)

    def forward(self, x):
        residual = x
        x = self.dwconv(x)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = self.act(x)
        x = self.pwconv2(x)
        return residual + x


class TDEncoder(nn.Module):
    """
    Lightweight TD-only encoder:
    - 4 downsample stages
    - each stage has one ConvNeXt-style local block
    """
    def __init__(self, dims):
        super().__init__()
        if not isinstance(dims, (list, tuple)) or len(dims) < 2:
            raise ValueError(f"td_encoder_dims must be a list/tuple of length>=2, got {dims}")
        self.dims = [int(v) for v in dims]
        in_c = 1
        self.downsamples = nn.ModuleList()
        self.blocks = nn.ModuleList()
        for d in self.dims:
            self.downsamples.append(
                nn.Sequential(
                    nn.Conv2d(in_c, d, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(d),
                    nn.GELU(),
                )
            )
            self.blocks.append(TDConvNeXtBlock(d))
            in_c = d

    def forward(self, x):
        feats = []
        for down, block in zip(self.downsamples, self.blocks):
            x = down(x)
            x = block(x)
            feats.append(x)
        return feats


class TDGatedFusion(nn.Module):
    def __init__(self, dim: int, hidden_ratio: float = 0.5):
        super().__init__()
        hidden_dim = max(32, int(dim * float(hidden_ratio)))
        self.td_proj = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
        )
        self.gate_net = nn.Sequential(
            nn.Conv2d(dim * 2, hidden_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )

    def forward(self, main_feat, td_feat):
        td_feat = self.td_proj(td_feat)
        gate = self.gate_net(torch.cat([main_feat, td_feat], dim=1))
        return main_feat + gate * td_feat


class AlignModelVDA(nn.Module):
    """
    Distill from Video-Depth-Anything teacher:
      1) Encoder spatial features
      2) Spatial-temporal head outputs (depth + temporal hidden states)
    Input tensors are expected as [B, T, C, H, W].
    Exposed branches:
      - student_aop: AOP/TSD stream (query stream)
      - student_cop: COP/RGB stream (key/value stream)
      - teacher_gt:  teacher supervision stream (Video-Depth-Anything, frozen)
    """

    def __init__(self, config=None):
        super().__init__()
        config = config or {}

        model_configs = {
            "vits": {"encoder": "vits", "features": 64, "out_channels": [48, 96, 192, 384]},
            "vitb": {"encoder": "vitb", "features": 128, "out_channels": [96, 192, 384, 768]},
            "vitl": {"encoder": "vitl", "features": 256, "out_channels": [256, 512, 1024, 1024]},
        }

        encoder_type = config.get("encoder_type", "vitb")
        if encoder_type not in model_configs:
            raise ValueError(f"Unsupported encoder_type={encoder_type}, expected one of {list(model_configs.keys())}")
        params = model_configs[encoder_type]

        temporal_num_frames = int(config.get("temporal_num_frames", 32))
        temporal_pe = str(config.get("temporal_pe", "ape"))
        use_clstoken = bool(config.get("use_clstoken", False))
        self.use_td_in_student_head = False

        # 1) Video-Depth-Anything teacher (frozen, full model)
        self.teacher = VideoDepthAnything(
            **params,
            use_clstoken=use_clstoken,
            num_frames=temporal_num_frames,
            pe=temporal_pe,
        )
        self.teacher_encoder_type = encoder_type

        vda_ckpt = config.get("vda_ckpt")
        if not vda_ckpt:
            raise ValueError("model_params.vda_ckpt is required for Video-Depth-Anything distillation")
        if not os.path.exists(vda_ckpt):
            raise FileNotFoundError(f"Video-Depth-Anything checkpoint not found: {vda_ckpt}")

        teacher_state = torch.load(vda_ckpt, map_location="cpu", weights_only=True)
        if isinstance(teacher_state, dict):
            if "model" in teacher_state and isinstance(teacher_state["model"], dict):
                teacher_state = teacher_state["model"]
            elif "state_dict" in teacher_state and isinstance(teacher_state["state_dict"], dict):
                teacher_state = teacher_state["state_dict"]
        teacher_state = {
            (k[7:] if isinstance(k, str) and k.startswith("module.") else k): v
            for k, v in teacher_state.items()
        }
        self.teacher.load_state_dict(teacher_state, strict=True)
        self.teacher.eval()
        for p in self.teacher.parameters():
            p.requires_grad = False

        # 1.5) Student COP branch (trainable by default), structure aligned with teacher.
        self.enable_student_cop_branch = bool(config.get("enable_student_cop_branch", True))
        self.student_cop_trainable = bool(config.get("student_cop_trainable", True))
        self.student_cop = None
        if self.enable_student_cop_branch:
            self.student_cop = VideoDepthAnything(
                **params,
                use_clstoken=use_clstoken,
                num_frames=temporal_num_frames,
                pe=temporal_pe,
            )
            # Keep COP branch architecture identical to teacher initialization.
            self.student_cop.load_state_dict(teacher_state, strict=True)
            for p in self.student_cop.parameters():
                p.requires_grad = self.student_cop_trainable

        # 2) Student encoder + student temporal head (trainable)
        self.tsd_in_chans = int(config.get("tsd_in_chans", 1))
        if self.tsd_in_chans <= 0:
            raise ValueError(f"tsd_in_chans must be positive, got {self.tsd_in_chans}")
        selected_indices = config.get("tsd_channel_indices", None)
        if selected_indices is None:
            tsd_input_type = str(config.get("tsd_input_type", "td")).lower()
            if tsd_input_type == "td":
                selected_indices = [0]
            elif tsd_input_type == "sd":
                selected_indices = [1, 2]
            else:
                selected_indices = list(range(self.tsd_in_chans))
        self.tsd_channel_indices = [int(v) for v in selected_indices]
        self.td_channel_pos = self.tsd_channel_indices.index(0) if 0 in self.tsd_channel_indices else None
        self.requires_external_td = self.use_td_in_student_head and self.td_channel_pos is None
        self.tsd_model = DepthAnythingV2(
            encoder=params["encoder"],
            features=params["features"],
            out_channels=params["out_channels"],
        )
        self.tsd_encoder = self.tsd_model.pretrained
        self.tsd_encoder_type = encoder_type
        self._set_tsd_encoder_input_channels(self.tsd_in_chans)

        # 2.5) Student RGB encoder (optional, initialized from teacher weights, can be frozen/unfrozen)
        self.enable_student_rgb_encoder = bool(config.get("enable_student_rgb_encoder", False))
        self.student_rgb_encoder = None
        if self.enable_student_rgb_encoder:
            self.student_rgb_encoder = VideoDepthAnything(
                **params,
                use_clstoken=use_clstoken,
                num_frames=temporal_num_frames,
                pe=temporal_pe,
            )
            # Load only pretrained weights from teacher (not the temporal head)
            teacher_state = self.teacher.state_dict()
            student_rgb_state = {
                k.replace("pretrained.", ""): v
                for k, v in teacher_state.items()
                if k.startswith("pretrained.")
            }
            missing, unexpected = self.student_rgb_encoder.load_state_dict(student_rgb_state, strict=False)
            print(f"[AlignModelVDA] Student RGB encoder loaded keys: {len(student_rgb_state)}")
            print(f"[AlignModelVDA] RGB encoder missing: {missing}")
            print(f"[AlignModelVDA] RGB encoder unexpected: {unexpected}")
            # Freeze by default, will be controlled by freeze_warmup_groups in trainer
            for p in self.student_rgb_encoder.parameters():
                p.requires_grad = True  # Allow trainer to control freezing

        self.student_head = DPTHeadTemporal(
            self.tsd_model.pretrained.embed_dim,
            params["features"],
            use_bn=False,
            out_channels=params["out_channels"],
            use_clstoken=use_clstoken,
            num_frames=temporal_num_frames,
            pe=temporal_pe,
        )
        self.use_teacher_head_for_student = bool(config.get("use_teacher_head_for_student", False))

        # Initialize student head from teacher head weights
        enable_init_student_head_from_teacher = bool(config.get("enable_init_student_head_from_teacher", True))
        if enable_init_student_head_from_teacher:
            teacher_state = self.teacher.state_dict()
            student_head_state = {
                k.replace("head.", ""): v
                for k, v in teacher_state.items()
                if k.startswith("head.")
            }
            missing, unexpected = self.student_head.load_state_dict(student_head_state, strict=False)
            print(f"[AlignModelVDA] Student head loaded keys: {len(student_head_state)}")
            print(f"[AlignModelVDA] Missing keys: {missing}")
            print(f"[AlignModelVDA] Unexpected keys: {unexpected}")
            
            # 打印实际加载的key（按类型分组）
            loaded_keys = set(student_head_state.keys()) - set(missing)
            motion_keys = [k for k in loaded_keys if 'motion' in k]
            scratch_keys = [k for k in loaded_keys if 'scratch' in k]
            project_keys = [k for k in loaded_keys if 'project' in k or 'resize' in k]
            print(f"[AlignModelVDA] Loaded motion_modules keys: {len(motion_keys)}")
            print(f"[AlignModelVDA] Loaded scratch keys: {len(scratch_keys)}")
            print(f"[AlignModelVDA] Loaded project/resize keys: {len(project_keys)}")
            if motion_keys:
                print(f"[AlignModelVDA] Motion keys sample: {motion_keys[:5]}")
            print("[AlignModelVDA] Student head initialized from teacher head weights")

        if self.use_teacher_head_for_student:
            for p in self.student_head.parameters():
                p.requires_grad = False
            print("[AlignModelVDA] Using frozen teacher.head for student decoding; student_head is bypassed")

        # 3) Cross-attention (student query -> teacher key/value)
        self.enable_cross_attention = bool(config.get("enable_cross_attention", True))
        self.return_raw_tsd = bool(config.get("return_raw_tsd", False))
        self.cross_attn_levels = config.get("cross_attn_levels", None)
        self.cross_attn_dropout = float(config.get("cross_attn_dropout", 0.0))
        self.cross_attn_heads = int(config.get("cross_attn_heads", 8))
        self.detach_cross_attn_kv = bool(config.get("detach_cross_attn_kv", True))

        embed_dim = self.teacher.pretrained.embed_dim
        if embed_dim % self.cross_attn_heads != 0:
            self.cross_attn_heads = max(1, math.gcd(embed_dim, self.cross_attn_heads))

        num_levels = len(self.teacher.intermediate_layer_idx[self.teacher_encoder_type])
        self.cross_attn = nn.ModuleList(
            [
                nn.MultiheadAttention(
                    embed_dim=embed_dim,
                    num_heads=self.cross_attn_heads,
                    dropout=self.cross_attn_dropout,
                    batch_first=True,
                )
                for _ in range(num_levels)
            ]
        )
        self.cross_attn_q_norm = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_levels)])
        self.cross_attn_kv_norm = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_levels)])
        self.cross_attn_out_norm = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_levels)])

        # 4) Optional TD-only branch + gated fusion before cross-attention
        self.enable_td_feature_fusion = bool(config.get("enable_td_feature_fusion", False))
        self.td_fusion_levels = config.get("td_fusion_levels", [2, 3])
        self.td_fusion_levels = sorted({int(v) for v in self.td_fusion_levels if 0 <= int(v) < num_levels})
        td_encoder_dims = config.get("td_encoder_dims", [32, 64, 128, 192])
        td_gate_hidden_ratio = float(config.get("td_gate_hidden_ratio", 0.5))
        self.td_encoder = None
        self.td_level_proj = None
        self.td_fusion_blocks = None
        if self.enable_td_feature_fusion:
            self.td_encoder = TDEncoder(td_encoder_dims)
            self.td_level_proj = nn.ModuleList(
                [nn.Conv2d(self.td_encoder.dims[min(i, len(self.td_encoder.dims) - 1)], embed_dim, kernel_size=1) for i in range(num_levels)]
            )
            self.td_fusion_blocks = nn.ModuleList(
                [TDGatedFusion(embed_dim, hidden_ratio=td_gate_hidden_ratio) for _ in range(num_levels)]
            )

    def _set_tsd_encoder_input_channels(self, in_chans):
        """
        Adapt student encoder patch embedding to accept custom input channels.
        """
        patch_embed = self.tsd_encoder.patch_embed
        old_proj = patch_embed.proj
        if old_proj.in_channels == in_chans:
            patch_embed.in_chans = in_chans
            return

        new_proj = nn.Conv2d(
            in_channels=in_chans,
            out_channels=old_proj.out_channels,
            kernel_size=old_proj.kernel_size,
            stride=old_proj.stride,
            padding=old_proj.padding,
            dilation=old_proj.dilation,
            groups=old_proj.groups,
            bias=old_proj.bias is not None,
            padding_mode=old_proj.padding_mode,
        )

        with torch.no_grad():
            old_w = old_proj.weight
            old_c = old_w.shape[1]
            if in_chans == 1:
                new_w = old_w.mean(dim=1, keepdim=True)
            elif in_chans < old_c:
                new_w = old_w[:, :in_chans, :, :].clone()
            else:
                repeat_factor = math.ceil(in_chans / old_c)
                new_w = old_w.repeat(1, repeat_factor, 1, 1)[:, :in_chans, :, :]
                new_w = new_w * (old_c / float(in_chans))
            new_proj.weight.copy_(new_w)
            if old_proj.bias is not None:
                new_proj.bias.copy_(old_proj.bias)

        patch_embed.proj = new_proj
        patch_embed.in_chans = in_chans

    @staticmethod
    def _flatten_video(x_btchw):
        if x_btchw.dim() != 5:
            raise ValueError(f"Expected [B,T,C,H,W], got shape={tuple(x_btchw.shape)}")
        b, t, c, h, w = x_btchw.shape
        return x_btchw.reshape(b * t, c, h, w), b, t

    @staticmethod
    def _token_tuple_to_map_feats(token_feats, patch_h, patch_w):
        maps = []
        for patch_tokens, _cls in token_feats:
            b, n, c = patch_tokens.shape
            if n != patch_h * patch_w:
                raise ValueError(f"Token count mismatch: tokens={n}, patch_h*patch_w={patch_h*patch_w}")
            fmap = patch_tokens.transpose(1, 2).reshape(b, c, patch_h, patch_w).contiguous()
            maps.append(fmap)
        return tuple(maps)

    @staticmethod
    def _map_feats_to_token_tuple(map_feats, cls_tokens):
        out = []
        for fmap, cls_tok in zip(map_feats, cls_tokens):
            tokens = fmap.flatten(2).transpose(1, 2).contiguous()
            out.append((tokens, cls_tok))
        return tuple(out)

    @staticmethod
    def _run_temporal_head_with_intermediate_features(
        head,
        out_features,
        x_shape,
        cached_hidden_state_list=None,
        td_tensor=None,
    ):
        _, tlen, _, h, w = x_shape
        patch_h, patch_w = h // 14, w // 14
        kwargs = {
            "cached_hidden_state_list": cached_hidden_state_list,
            "return_temporal_feats": True,
        }
        if td_tensor is not None and getattr(head, "supports_td_tensor", False):
            if td_tensor.dim() != 5:
                raise ValueError(f"Expected td_tensor shape [B,T,1,H,W] or [B,1,T,H,W], got {tuple(td_tensor.shape)}")
            if td_tensor.shape[1] == tlen and td_tensor.shape[2] == 1:
                td_tensor = td_tensor.permute(0, 2, 1, 3, 4).contiguous()
            elif not (td_tensor.shape[1] == 1 and td_tensor.shape[2] == tlen):
                raise ValueError(f"Unexpected td_tensor shape {tuple(td_tensor.shape)} for T={tlen}")
            kwargs["td_tensor"] = td_tensor
        return head(out_features, patch_h, patch_w, tlen, **kwargs)

    @torch.no_grad()
    def forward_teacher(self, image_btchw, return_temporal_feats=False):
        b, t, _, h, w = image_btchw.shape
        token_feats = self.teacher.forward_features(image_btchw)
        map_feats = self._token_tuple_to_map_feats(token_feats, h // 14, w // 14)
        depth_bt_hw, head_states, temporal_feats = self._run_temporal_head_with_intermediate_features(
            self.teacher.head,
            token_feats,
            image_btchw.shape,
        )
        if return_temporal_feats:
            return map_feats, depth_bt_hw, head_states, temporal_feats
        return map_feats, depth_bt_hw, head_states

    def forward_student_cop(self, image_btchw, return_temporal_feats=False):
        if self.student_cop is None:
            raise RuntimeError(
                "student_cop branch is disabled. Set model_params.enable_student_cop_branch=true "
                "to use student COP features."
            )
        _, _, _, h, w = image_btchw.shape
        token_feats = self.student_cop.forward_features(image_btchw)
        map_feats = self._token_tuple_to_map_feats(token_feats, h // 14, w // 14)
        depth_bt_hw, head_states, temporal_feats = self._run_temporal_head_with_intermediate_features(
            self.student_cop.head,
            token_feats,
            image_btchw.shape,
        )
        if return_temporal_feats:
            return map_feats, depth_bt_hw, head_states, temporal_feats
        return map_feats, depth_bt_hw, head_states

    def forward_tsd_tokens(self, tsd_btchw):
        tsd, _, _ = self._flatten_video(tsd_btchw)
        token_feats = self.tsd_encoder.get_intermediate_layers(
            tsd,
            n=self.tsd_model.intermediate_layer_idx[self.tsd_encoder_type],
            return_class_token=True,
        )
        return token_feats

    def forward_student_head(
        self,
        token_feats,
        x_shape,
        cached_hidden_state_list=None,
        return_temporal_feats=False,
        td_tensor=None,
    ):
        head = self.teacher.head if self.use_teacher_head_for_student else self.student_head
        td_tensor_to_use = None if self.use_teacher_head_for_student else td_tensor
        depth, head_states, temporal_feats = self._run_temporal_head_with_intermediate_features(
            head,
            token_feats,
            x_shape,
            cached_hidden_state_list=cached_hidden_state_list,
            td_tensor=td_tensor_to_use,
        )
        if return_temporal_feats:
            return depth, head_states, temporal_feats
        return depth, head_states

    def apply_cross_attention(self, tsd_feats, teacher_feats):
        aligned_feats = []
        levels = range(len(tsd_feats))
        if self.cross_attn_levels is not None:
            levels = [i for i in self.cross_attn_levels if 0 <= i < len(tsd_feats)]

        for i, (f_tsd, f_teacher) in enumerate(zip(tsd_feats, teacher_feats)):
            if i not in levels:
                aligned_feats.append(f_tsd)
                continue

            if f_tsd.shape[-2:] != f_teacher.shape[-2:]:
                f_teacher = F.interpolate(f_teacher, size=f_tsd.shape[-2:], mode="bilinear", align_corners=False)

            b, c, h, w = f_tsd.shape
            tsd_tokens = f_tsd.flatten(2).transpose(1, 2)
            teacher_tokens = f_teacher.flatten(2).transpose(1, 2)
            if self.detach_cross_attn_kv:
                teacher_tokens = teacher_tokens.detach()

            q = self.cross_attn_q_norm[i](tsd_tokens)
            kv = self.cross_attn_kv_norm[i](teacher_tokens)
            attn_out, _ = self.cross_attn[i](q, kv, kv, need_weights=False)
            tsd_tokens = self.cross_attn_out_norm[i](tsd_tokens + attn_out)

            aligned = tsd_tokens.transpose(1, 2).reshape(b, c, h, w)
            aligned_feats.append(aligned)

        return tuple(aligned_feats)

    def _resolve_td_source(self, tsd_btchw, td_btchw=None):
        if self.td_channel_pos is not None:
            return tsd_btchw[:, :, self.td_channel_pos : self.td_channel_pos + 1, :, :].contiguous()
        if td_btchw is None:
            raise ValueError(
                "TD feature fusion requires TD input, but configured tsd_channel_indices do not include channel 0. "
                "Please pass td_btchw with shape [B,T,1,H,W] (raw TD channel) to forward()."
            )
        if td_btchw.dim() != 5 or td_btchw.shape[2] != 1:
            raise ValueError(f"Expected td_btchw shape [B,T,1,H,W], got {tuple(td_btchw.shape)}")
        if td_btchw.shape[0] != tsd_btchw.shape[0] or td_btchw.shape[1] != tsd_btchw.shape[1]:
            raise ValueError(
                f"td_btchw batch/time mismatch with tsd_btchw: td={tuple(td_btchw.shape[:2])}, "
                f"tsd={tuple(tsd_btchw.shape[:2])}"
            )
        return td_btchw.contiguous()

    def _fuse_td_features(self, tsd_feats, td_btchw):
        if not self.enable_td_feature_fusion or self.td_encoder is None:
            return tsd_feats
        td_bt, _, _ = self._flatten_video(td_btchw)
        td_pyramid = self.td_encoder(td_bt)
        fused_feats = []
        for i, f_tsd in enumerate(tsd_feats):
            if i not in self.td_fusion_levels:
                fused_feats.append(f_tsd)
                continue
            src = td_pyramid[min(i, len(td_pyramid) - 1)]
            td_map = self.td_level_proj[i](src)
            if td_map.shape[-2:] != f_tsd.shape[-2:]:
                td_map = F.interpolate(td_map, size=f_tsd.shape[-2:], mode="bilinear", align_corners=False)
            fused_feats.append(self.td_fusion_blocks[i](f_tsd, td_map))
        return tuple(fused_feats)

    def forward(
        self,
        student_aop_btchw,
        student_cop_btchw=None,
        teacher_gt_btchw=None,
        student_cached_states=None,
        td_btchw=None,
        return_dict=True,
        debug_replica=False,
    ):
        res = {}
        if student_aop_btchw.shape[2] != self.tsd_in_chans:
            raise ValueError(
                f"Expected AOP/TSD input channels={self.tsd_in_chans}, got {student_aop_btchw.shape[2]}"
            )
        if debug_replica:
            print(
                f"[Replica] device={student_aop_btchw.device} local_batch={student_aop_btchw.shape[0]} "
                f"tlen={student_aop_btchw.shape[1]}"
            )
        _, _, _, h, w = student_aop_btchw.shape
        patch_h, patch_w = h // 14, w // 14

        tsd_token_feats = self.forward_tsd_tokens(student_aop_btchw)
        tsd_feats = self._token_tuple_to_map_feats(tsd_token_feats, patch_h, patch_w)
        if self.enable_td_feature_fusion:
            td_for_fusion = self._resolve_td_source(student_aop_btchw, td_btchw=td_btchw)
            tsd_feats = self._fuse_td_features(tsd_feats, td_for_fusion)
        if student_cop_btchw is None and teacher_gt_btchw is None:
            res["tsd_features"] = tsd_feats
            return res

        cop_feats = None
        cop_depth = None
        cop_head_states = None
        cop_temporal_feats = None
        if student_cop_btchw is not None:
            if student_cop_btchw.dim() != 5:
                raise ValueError(
                    f"Expected student_cop_btchw shape [B,T,3,H,W], got {tuple(student_cop_btchw.shape)}"
                )
            cop_feats, cop_depth, cop_head_states, cop_temporal_feats = self.forward_student_cop(
                student_cop_btchw,
                return_temporal_feats=True,
            )

        teacher_feats = None
        teacher_depth = None
        teacher_head_states = None
        teacher_temporal_feats = None
        if teacher_gt_btchw is not None:
            teacher_feats, teacher_depth, teacher_head_states, teacher_temporal_feats = self.forward_teacher(
                teacher_gt_btchw,
                return_temporal_feats=True,
            )

        kv_feats = cop_feats if cop_feats is not None else teacher_feats
        if self.enable_cross_attention:
            if kv_feats is None:
                raise RuntimeError(
                    "Cross-attention needs key/value features from either student_cop_btchw or teacher_gt_btchw."
                )
            aligned_tsd_feats = self.apply_cross_attention(tsd_feats, kv_feats)
            res["tsd_features"] = aligned_tsd_feats
            if self.return_raw_tsd:
                res["tsd_features_raw"] = tsd_feats
        else:
            aligned_tsd_feats = tsd_feats
            res["tsd_features"] = aligned_tsd_feats

        cls_tokens = tuple(cls for _, cls in tsd_token_feats)
        aligned_token_feats = self._map_feats_to_token_tuple(aligned_tsd_feats, cls_tokens)
        td_tensor = None
        if self.use_td_in_student_head:
            td_tensor = self._resolve_td_source(student_aop_btchw, td_btchw=td_btchw)
        student_depth, student_head_states, student_temporal_feats = self.forward_student_head(
            aligned_token_feats,
            student_aop_btchw.shape,
            cached_hidden_state_list=student_cached_states,
            return_temporal_feats=True,
            td_tensor=td_tensor,
        )

        if not return_dict:
            return student_depth

        if teacher_feats is not None:
            res["vda_features"] = teacher_feats
        if teacher_depth is not None:
            res["teacher_depth"] = teacher_depth
        res["student_depth"] = student_depth
        if teacher_head_states is not None:
            res["teacher_head_states"] = teacher_head_states
        res["student_head_states"] = student_head_states
        if teacher_temporal_feats is not None:
            res["teacher_temporal_features"] = teacher_temporal_feats
        if cop_feats is not None:
            res["student_cop_features"] = cop_feats
            res["student_cop_depth"] = cop_depth
            res["student_cop_head_states"] = cop_head_states
            res["student_cop_temporal_features"] = cop_temporal_feats
        res["student_temporal_features"] = student_temporal_feats
        res["student_cached_states"] = student_head_states
        return res


# Alias for trainer compatibility
MyModel = AlignModelVDA
