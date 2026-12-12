# TacVerse数据集

"""
TacVerse 三维力回归 Dataset。

继承原始分类 Dataset 的 ReplayBuffer 读取逻辑。
使用 Zarr 中已有的 train / val / test 划分。
原结构和dual_branch结构都在这
"""
# 双分支力回归, 数据集使用tacverse_force_regression_dual/cache_copy1（RGB）
#! 注意是否进行RGB->BGR的转换

import copy
import cv2
import numpy as np
import torch
import zarr
import hashlib
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from UniT.dataset.tactile_ycb_classification_dataset import (
    TactileYcbClassificationDataset
)

from UniT.dataset.dual_branch_preprocess_frozen import (
    preprocess_dual_branch
)


class TactileForceRegressionDataset(
    TactileYcbClassificationDataset
):

    def __init__(
        self,
        dataset_path,
        image_shape=(128, 160)
    ):

        # 复用父类加载 Zarr 的逻辑
        super().__init__(
            dataset_path=dataset_path,
            image_shape=image_shape,
            seed=42,
            val_ratio=0.0
        )

        # 不使用父类的随机划分
        # 直接读取转换时保存的固定 split
        root = zarr.open_group(
            dataset_path, mode="r"
        )

        split = np.asarray(
            root["data"]["split"][:]
        )

        if len(split) != self.replay_buffer.n_steps:
            raise ValueError("split 长度不匹配")

        self.indices = np.flatnonzero(split == 0)
        self.val_indices = np.flatnonzero(split == 1)
        self.test_indices = np.flatnonzero(split == 2)

        assert len(self.indices) == 3835
        assert len(self.val_indices) == 1279
        assert len(self.test_indices) == 1278

        self.image_shape = tuple(image_shape)

    def get_test_dataset(self):

        test_set = copy.copy(self)
        test_set.indices = self.test_indices

        return test_set

    def __getitem__(self, idx):

        threadpool_limits(1)

        global_idx = int(self.indices[idx])

        data = self.replay_buffer.get_steps_slice(
            global_idx,
            global_idx + 1
        )

        rgb = np.asarray(data["image"][0])

        force = np.asarray(
            data["force"][0],
            dtype=np.float32
        )

        # 原始 UniT 的图像预处理
        image = rgb.astype(np.float32) / 255.0

        H, W = self.image_shape

        if image.shape[:2] != (H, W):
            image = cv2.resize(image, (W, H))

        return {
            "image": torch.from_numpy(
                np.ascontiguousarray(image)
            ),
            "force": torch.from_numpy(force.copy())
        }


class DynamicDualBranchTactileForceRegressionDataset(
    TactileForceRegressionDataset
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

        global_idx = int(self.indices[idx])

        data = self.replay_buffer.get_steps_slice(
            global_idx,
            global_idx + 1
        )

        rgb = np.asarray(data["image"][0])

        force = np.asarray(
            data["force"][0],
            dtype=np.float32
        )

        # 先在240×320检测Marker和修复Surface
        # 再缩放到128×160
        result = preprocess_dual_branch(
            rgb_uint8=rgb,
            resized_image_shape=self.image_shape,
            second_branch_mode=self.second_branch_mode,
        )

        result["force"] = torch.from_numpy(
            force.copy()
        )

        return result


class DualBranchTactileForceRegressionDataset(DynamicDualBranchTactileForceRegressionDataset):
    """Copy1 cache reader; retain the original raw loading, fixed splits and constructor RNG behavior."""
    def __init__(self, dataset_path, cache_path, image_shape=(128, 160), second_branch_mode="binary_marker"):
        super().__init__(dataset_path=dataset_path, image_shape=image_shape,
                         second_branch_mode=second_branch_mode)
        self.cache_path = Path(cache_path)
        self.manifest = json.loads((self.cache_path / 'manifest.json').read_text())
        expected = dict(source_path=str(Path(dataset_path).resolve()),
                        image_shape=list(image_shape), second_branch_mode=second_branch_mode)
        if self.manifest['dataset_parameters'] != expected:
            raise ValueError('Force cache parameters mismatch')
        from UniT.dataset import dual_branch_preprocess_frozen
        digest = hashlib.sha256(Path(dual_branch_preprocess_frozen.__file__).read_bytes()).hexdigest()
        if self.manifest['preprocess_sha256'] != digest or not self.manifest['verification']['exact_equal']:
            raise ValueError('Force cache preprocessing provenance/equality verification mismatch')
        for key, current in [('train_indices', self.indices), ('val_indices', self.val_indices),
                             ('test_indices', self.test_indices)]:
            if not np.array_equal(np.load(self.cache_path / (key + '.npy')), current):
                raise ValueError('Force cache original fixed split mismatch: ' + key)
        self._cached_arrays = None
        print('[Force copy1 cache] fixed train/val/test counts:', len(self.indices), len(self.val_indices),
              len(self.test_indices), '; test not used for training or validation', flush=True)

    def __getitem__(self, idx):
        if self._cached_arrays is None:
            self._cached_arrays = {key: np.load(self.cache_path / (key + '.npy'), mmap_mode='r')
                                   for key in ['image', 'surface_image', 'marker_image', 'force']}
        global_idx = int(self.indices[idx])
        result = {key: np.array(self._cached_arrays[key][global_idx], copy=True)
                  for key in ['image', 'surface_image', 'marker_image']}

        # 是否对surface进行RGB->BGR转换
        result['surface_image'] = result['surface_image'][..., [2, 1, 0]] 

        result['force'] = torch.from_numpy(np.array(self._cached_arrays['force'][global_idx], copy=True))
        return result
