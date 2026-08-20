import os
import re
import cv2
from tianmoucv.data import TianmoucDataReader
from tianmoucv.data import cone_tmdat_to_npy,rod_tmdat_to_npy,multiple_rods_tmdat_to_npy
import numpy as np
import random
import torch
import sys
import torch.nn.functional as F

# Tools
def center_crop_numpy(arr, target_height=320, target_width=640):
    height, width = arr.shape[:2]
    start_height = (height - target_height) // 2
    start_width = (width - target_width) // 2
    end_height = start_height + target_height
    end_width = start_width + target_width
    if len(arr.shape) == 3:
        return arr[start_height:end_height, start_width:end_width, :]
    else:
        return arr[start_height:end_height, start_width:end_width]

def pad_to_multiple_of_14(img, is_numpy=True):
    # img: numpy array (H, W, C) or (H, W)
    h, w = img.shape[:2]
    new_h = ((h + 13) // 14) * 14
    new_w = ((w + 13) // 14) * 14
    pad_h = new_h - h
    pad_w = new_w - w
    if is_numpy:
        if len(img.shape) == 3:
            return np.pad(img, ((0, pad_h), (0, pad_w), (0, 0)), mode='constant')
        else:
            return np.pad(img, ((0, pad_h), (0, pad_w)), mode='constant')
    else:
        if len(img.shape) == 3:
            return F.pad(img, (0, pad_w, 0, pad_h))
        else:
            return F.pad(img, (0, pad_w, 0, pad_h))

def random_flip(img, p=0.5):
    if random.random() < p:
        if isinstance(img, np.ndarray):
            return np.flip(img, axis=1).copy()
        else:
            return torch.flip(img, dims=[-1])
    return img

def color_jitter(img, brightness=0.2, contrast=0.2, saturation=0.2):
    # img: numpy array, float32, [0,1]
    if random.random() < 0.8:
        # Brightness
        factor = 1.0 + (random.random() * 2 - 1) * brightness
        img = np.clip(img * factor, 0, 1)
    if random.random() < 0.8:
        # Contrast
        mean = img.mean(axis=(0,1), keepdims=True)
        factor = 1.0 + (random.random() * 2 - 1) * contrast
        img = np.clip((img - mean) * factor + mean, 0, 1)
    if random.random() < 0.8:
        # Saturation
        gray = img.mean(axis=2, keepdims=True)
        factor = 1.0 + (random.random() * 2 - 1) * saturation
        img = np.clip((img - gray) * factor + gray, 0, 1)
    return img

def random_crop_numpy(arr, crop_h, crop_w):
    h, w = arr.shape[:2]
    if h == crop_h and w == crop_w:
        return arr
    top = random.randint(0, h - crop_h)
    left = random.randint(0, w - crop_w)
    if len(arr.shape) == 3:
        return arr[top:top+crop_h, left:left+crop_w, :]
    else:
        return arr[top:top+crop_h, left:left+crop_w]

def fixed_14_multiple_crop_size(h, w, crop_h=336, crop_w=672):
    # 固定输出尺寸，且为14的倍数，默认336x672（可改）
    crop_h = min(((crop_h + 13) // 14) * 14, h)
    crop_w = min(((crop_w + 13) // 14) * 14, w)
    return crop_h, crop_w


def rgb_loader(file_path, augment=False):
    rgb = cv2.cvtColor(cv2.imread(file_path), cv2.COLOR_BGR2RGB) / 255.0
    if augment:
        rgb = color_jitter(rgb)
        rgb = random_flip(rgb)
    rgb = pad_to_multiple_of_14(rgb, is_numpy=True)
    rgb = center_crop_numpy(rgb, target_height=320, target_width=640)
    return rgb


def depth_loader(file_path, clip_distance=80.0):
    depth = np.load(file_path)
    depth = center_crop_numpy(depth, target_height=320, target_width=640)
    # Normalize depth to [0, 1] range like the original dataset
    # valid_mask = (depth > 0) & (depth < clip_distance)
    # depth = np.clip(depth, 0, clip_distance)
    # depth = depth / clip_distance
    return depth


def seg_loader(file_path):
    seg = np.load(file_path)
    seg = center_crop_numpy(seg, target_height=320, target_width=640)
    return seg


def flow_loader(file_path):
    flow = np.load(file_path)   
    flow = center_crop_numpy(flow, target_height=320, target_width=640)
    return flow

def block_stdout():
    # 复制标准输出文件描述符，保存起来
    sys.stdout.flush()
    new_stdout = os.dup(1)  # 1 是 stdout 的fd
    devnull = os.open(os.devnull, os.O_WRONLY)
    os.dup2(devnull, 1)  # 把 stdout 指向 /dev/null
    os.close(devnull)
    return new_stdout

def restore_stdout(saved_stdout):
    sys.stdout.flush()
    os.dup2(saved_stdout, 1)  # 恢复 stdout
    os.close(saved_stdout)

def tianmou_loader(tmc_sample_reader, file_path, cop_idx):
    """
    使用TianmoucDataReader的工具函数处理数据
    模仿tianmoucSeg_meta.py的方式：只使用reader的工具函数，不依赖file_path初始化
    """
    H, W = [320, 640]
    
    # 直接读取数据文件（不通过reader读取）
    cone_data_path = os.path.join(file_path, 'cone', 'cone_encoded.tmdat')
    F0, cone_time_stampe = cone_tmdat_to_npy(cone_data_path, idx=cop_idx, mode='RGB', print_info=False)
    
    rod_data_path = os.path.join(file_path, 'rod', 'rod_encoded.tmdat')
    raw_diff, _ = multiple_rods_tmdat_to_npy(rod_data_path, idx=25 * cop_idx, length=26, print_info=False)

    raw_diff = torch.FloatTensor(raw_diff)
    
    # 只使用reader的工具函数tsd_preprocess
    _, TXYD = tmc_sample_reader.tsd_preprocess(raw_diff)
    
    # 保持 torch 流程，避免 numpy 往返
    tsd = TXYD.permute(1, 0, 2, 3).flip(-1).contiguous().float()
    F0 = torch.from_numpy(F0).flip(1).contiguous().float()
    if F0.ndim == 3 and F0.shape[-1] in (1, 3):
        F0 = F0.permute(2, 0, 1).contiguous()
    
    return F0, tsd


# # Dataloader

class TartanFolder(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset,
        rgb_loader=rgb_loader,
        depth_loader=depth_loader,
        seg_loader=seg_loader,
        flow_loader=flow_loader,
        tianmou_loader=tianmou_loader,
        ctsd=False,
        augment=True,
        eval_fixed_cop_idx=0,
    ):
        self.dataset = dataset
        self.rgb_loader = rgb_loader
        self.depth_loader = depth_loader
        self.seg_loader = seg_loader
        self.flow_loader = flow_loader
        self.tianmou_loader = tianmou_loader
        self.ctsd = ctsd
        self.augment = augment
        # Evaluation should be deterministic by default; set None to enable random cop_idx.
        self.eval_fixed_cop_idx = eval_fixed_cop_idx
        self._pose_cache = {}
        if len(self.dataset) > 0:
            first_path = self.dataset[0].get('tmc_dataset_path', None)
            if first_path:
                self.tmc_sample_reader = TianmoucDataReader(first_path,
                                                           N=1, camera_idx=0,
                                                           aop_denoise=False,
                                                           showList=False,
                                                           ifcache=False,
                                                           print_info=False,
                                                           _correct_sd_upsampler=True)
            else:
                raise ValueError("Cannot find tmc_dataset_path in dataset to initialize TianmoucDataReader")
        else:
            raise ValueError("dataset is empty, cannot initialize TianmoucDataReader")

    def __getitem__(self, index):
        cop_idx = self.eval_fixed_cop_idx if self.eval_fixed_cop_idx is not None else random.randint(0, 2)
        tsd_1, cop_1, cop_sptial_gt, sparse_depth_gt, valid_depth_mask, pose_seq, valid_pose_mask = self.get_clip(index, cop_idx)
        # 只做基础加载和 to tensor，不做增强和插值，后续在 GPU pipeline 完成
        # 返回: tsd [T,C,H,W], cop_1 [C,H,W], cop_sptial_gt [T,C,H,W], sparse_depth_gt [T,1,H,W], valid_depth_mask [T]
        return tsd_1[:25], cop_1, cop_sptial_gt, sparse_depth_gt[:25], valid_depth_mask[:25], pose_seq[:25], valid_pose_mask[:25]

    def _resolve_pose_path_from_depth_path(self, depth_path):
        depth_dir = os.path.dirname(depth_path)
        seq_dir = os.path.dirname(depth_dir)
        base_name = os.path.basename(depth_path).lower()
        if "_left_" in base_name or "left" in os.path.basename(depth_dir).lower():
            side = "left"
        elif "_right_" in base_name or "right" in os.path.basename(depth_dir).lower():
            side = "right"
        else:
            side = "right"

        pose_path = os.path.join(seq_dir, f"pose_{side}.txt")
        if not os.path.exists(pose_path):
            alt_side = "left" if side == "right" else "right"
            alt_pose_path = os.path.join(seq_dir, f"pose_{alt_side}.txt")
            if os.path.exists(alt_pose_path):
                pose_path = alt_pose_path
            else:
                raise FileNotFoundError(f"Cannot find pose file for depth path {depth_path}")
        return pose_path

    def _load_pose_table(self, pose_path):
        if pose_path not in self._pose_cache:
            pose_table = np.loadtxt(pose_path, dtype=np.float32)
            if pose_table.ndim == 1:
                pose_table = pose_table[None, :]
            if pose_table.shape[1] != 7:
                raise ValueError(f"Expected pose file with 7 values per line, got shape={pose_table.shape} for {pose_path}")
            self._pose_cache[pose_path] = pose_table
        return self._pose_cache[pose_path]

    @staticmethod
    def _frame_index_from_depth_path(depth_path):
        base_name = os.path.basename(depth_path)
        match = re.match(r"(\d+)", base_name)
        if match is None:
            raise ValueError(f"Cannot parse frame index from depth path: {depth_path}")
        return int(match.group(1))

    def _load_pose_for_depth_path(self, depth_path):
        pose_path = self._resolve_pose_path_from_depth_path(depth_path)
        pose_table = self._load_pose_table(pose_path)
        frame_idx = self._frame_index_from_depth_path(depth_path)
        if frame_idx < 0 or frame_idx >= pose_table.shape[0]:
            raise IndexError(
                f"Frame index {frame_idx} out of range for pose table {pose_path} with length {pose_table.shape[0]}"
            )
        return pose_table[frame_idx]

    def get_clip(self, index, cop_idx):
        cop_idx_str = str(cop_idx)
        tianmou_path = self.dataset[index]['tmc_dataset_path']
        cop_1, tsd_1 = self.tianmou_loader(self.tmc_sample_reader, tianmou_path, int(cop_idx))

        cop_sptial_gt_path = self.dataset[index][cop_idx_str]["cop_spatial_gt_path"]
        dir_name = os.path.dirname(cop_sptial_gt_path)
        base_name = os.path.basename(cop_sptial_gt_path)
        start_idx = int(os.path.splitext(base_name)[0])

        cop_sptial_gt_list = []
        for i in range(25):
            current_path = os.path.join(dir_name, f"{start_idx + i:06}.jpg")
            img = self.rgb_loader(current_path)
            img = torch.tensor(img, dtype=torch.float32).permute(2, 0, 1).contiguous()
            cop_sptial_gt_list.append(img)
        cop_sptial_gt = torch.stack(cop_sptial_gt_list, dim=0)

        # 加载稀疏深度 GT
        sparse_depth_gt = torch.zeros((25, 1, 320, 640), dtype=torch.float32)
        valid_depth_mask = torch.zeros(25, dtype=torch.bool)
        pose_seq = torch.zeros((25, 7), dtype=torch.float32)
        valid_pose_mask = torch.zeros(25, dtype=torch.bool)
        
        for aop_anno_idx, anno in self.dataset[index][cop_idx_str].items():
            # 过滤掉非 aop 标注项（例如 cop_spatial_gt_path）
            if aop_anno_idx == "cop_spatial_gt_path":
                continue
            left = anno.get('left') if isinstance(anno, dict) else None
            depth_path = left.get('depth_gt_path') if isinstance(left, dict) else None
            if depth_path is None:
                continue
            try:
                # aop_anno_idx 按原标注直接作为帧索引使用
                frame_idx = int(aop_anno_idx)
                if 0 <= frame_idx < 25:
                    gt_depth = self.depth_loader(depth_path)
                    gt_depth_tensor = torch.tensor(gt_depth, dtype=torch.float32).unsqueeze(0)  # [1, H, W]
                    sparse_depth_gt[frame_idx] = gt_depth_tensor
                    valid_depth_mask[frame_idx] = True
                    try:
                        pose_value = self._load_pose_for_depth_path(depth_path)
                        pose_seq[frame_idx] = torch.from_numpy(np.asarray(pose_value, dtype=np.float32))
                        valid_pose_mask[frame_idx] = True
                    except Exception as pose_error:
                        print(f"Warning: Failed to load pose for {depth_path}: {pose_error}")
            except Exception as e:
                print(f"Warning: Failed to load depth at {depth_path}: {e}")

        return tsd_1, cop_1, cop_sptial_gt, sparse_depth_gt, valid_depth_mask, pose_seq, valid_pose_mask

    def __len__(self):
        return len(self.dataset)

class Train_TartanFolder(TartanFolder):
    def __init__(self, train_set, **kwargs):
        super().__init__(train_set, **kwargs)

class Test_TartanFolder(TartanFolder):
    def __init__(self, test_set, **kwargs):
        super().__init__(test_set, **kwargs)
