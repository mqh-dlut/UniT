
"""
双分支 TacVerse 形状分类 Dataset
继承原始 TactileYcbClassificationDataset。

保持原始分类任务的数据读取、训练/验证划分逻辑不变。
在 240×320 的 RGB 图像上执行冻结 v2 预处理，
然后将 Surface、Marker 缩放到模型输入尺寸。
"""

import numpy as np
import hashlib
import json
from pathlib import Path
import torch

from threadpoolctl import threadpool_limits

from UniT.dataset.tactile_ycb_classification_dataset import (
    TactileYcbClassificationDataset
)

from UniT.dataset.dual_branch_preprocess_frozen import (
    preprocess_dual_branch
)

# 后续进行 RGB + Gray 消融实验时使用
from UniT.dataset.dual_branch_rgb_gray_ablation import (
    preprocess_rgb_gray_ablation
)


class DynamicDualBranchTactileClassificationDataset(
    TactileYcbClassificationDataset
):

    def __init__(
        self,
        *args,
        second_branch_mode="binary_marker",
        **kwargs,
    ):
        self.second_branch_mode = second_branch_mode
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx):

        threadpool_limits(1)

        # 继承原始 Dataset 的数据划分
        global_idx = int(self.indices[idx])

        # 读取 Zarr 中的原始数据
        data = self.replay_buffer.get_steps_slice(
            global_idx,
            global_idx + 1
        )

        # 读取 240×320 的 uint8 RGB 图像
        rgb = np.asarray(data["image"][0])

        # 与原始分类任务使用相同的标签
        label = int(np.asarray(data["label"][0]).item())

        # 调用已经冻结的 v2 双分支预处理
        # 先在 240×320 检测与修复
        # 再缩放为 128×160
        result = preprocess_dual_branch(
            rgb_uint8=rgb,
            resized_image_shape=tuple(self.image_shape),
            second_branch_mode=self.second_branch_mode,
        )

        # 后续 RGB + Gray 消融实验时，
        # 使用下面的函数替换上面的预处理调用
        #
        # result = preprocess_rgb_gray_ablation(
        #     rgb_uint8=rgb,
        #     resized_image_shape=tuple(self.image_shape)
        # )

        # 增加分类标签
        result["label"] = torch.tensor(
            label,
            dtype=torch.long
        )

        return result


class OnlineBgrDualBranchTactileClassificationDataset(DynamicDualBranchTactileClassificationDataset):
    """Split cropped RGB images on demand and feed BGR Surface to the model."""

    def __getitem__(self, idx):
        result = super().__getitem__(idx)
        result["surface_image"] = np.ascontiguousarray(result["surface_image"][..., ::-1])
        return result


class DualBranchTactileClassificationDataset(DynamicDualBranchTactileClassificationDataset):
    """Copy1 cache reader retaining the original shuffle/split and integer class IDs."""
    def __init__(self, dataset_path, cache_path, seed=42, val_ratio=0.2, max_train_images=None,
                 image_shape=(128, 160), second_branch_mode="binary_marker"):
        super().__init__(dataset_path=dataset_path, seed=seed, val_ratio=val_ratio,
                         max_train_images=max_train_images, image_shape=image_shape,
                         second_branch_mode=second_branch_mode)
        self.cache_path = Path(cache_path)
        self.manifest = json.loads((self.cache_path / 'manifest.json').read_text())
        expected = dict(source_path=str(Path(dataset_path).resolve()), seed=seed, val_ratio=val_ratio,
                        max_train_images=max_train_images, image_shape=list(image_shape),
                        second_branch_mode=second_branch_mode)
        if self.manifest['dataset_parameters'] != expected:
            raise ValueError('Classification cache parameter mismatch')
        from UniT.dataset import dual_branch_preprocess_frozen
        digest = hashlib.sha256(Path(dual_branch_preprocess_frozen.__file__).read_bytes()).hexdigest()
        if digest != self.manifest['preprocess_sha256'] or not self.manifest['verification']['exact_equal']:
            raise ValueError('Classification cache preprocessing/equality mismatch')
        if not np.array_equal(np.load(self.cache_path / 'train_indices.npy'), self.indices):
            raise ValueError('Original shuffled training indices mismatch')
        if not np.array_equal(np.load(self.cache_path / 'val_indices.npy'), self.val_indices):
            raise ValueError('Original shuffled validation indices mismatch')
        mapping = Path(dataset_path).parent / 'class_mapping.json'
        if hashlib.sha256(mapping.read_bytes()).hexdigest() != self.manifest['class_mapping_sha256']:
            raise ValueError('Original class mapping changed')
        self._cached_arrays = None
        print('[Classification copy1 cache] train/val:', len(self.indices), len(self.val_indices),
              '; original class mapping and shuffle preserved', flush=True)

    def __getitem__(self, idx):
        if self._cached_arrays is None:
            self._cached_arrays = {key: np.load(self.cache_path / (key + '.npy'), mmap_mode='r')
                                   for key in ['image', 'surface_image', 'marker_image', 'label']}
        global_idx = int(self.indices[idx])
        result = {key: np.array(self._cached_arrays[key][global_idx], copy=True)
                  for key in ['image', 'surface_image', 'marker_image']}

        # 是否对surface进行RGB->BGR转换
        result['surface_image'] = result['surface_image'][..., [2, 1, 0]] 
        
        result['label'] = torch.tensor(int(self._cached_arrays['label'][global_idx]), dtype=torch.long)
        return result
