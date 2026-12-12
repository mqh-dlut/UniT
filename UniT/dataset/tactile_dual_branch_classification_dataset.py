
"""
双分支 TacVerse 形状分类 Dataset
继承原始 TactileYcbClassificationDataset。

保持原始分类任务的数据读取、训练/验证划分逻辑不变。
在 240×320 的 RGB 图像上执行冻结 v2 预处理，
然后将 Surface、Marker 缩放到模型输入尺寸。
"""
# 早期TacVerse分类实验

import numpy as np
import torch

from threadpoolctl import threadpool_limits

from UniT.dataset.tactile_ycb_classification_dataset import (
    TactileYcbClassificationDataset
)

from UniT.dataset.dual_branch_preprocess import (
    preprocess_dual_branch
)

# 后续进行 RGB + Gray 消融实验时使用
from UniT.dataset.dual_branch_rgb_gray_ablation import (
    preprocess_rgb_gray_ablation
)


class DualBranchTactileClassificationDataset(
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
