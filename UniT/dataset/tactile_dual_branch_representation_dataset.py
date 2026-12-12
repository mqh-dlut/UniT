
"""双分支触觉表征 Dataset。

继承原始 TactileRepresentationDataset，
保留原有采样方式和训练/验证划分。

当前阶段仅支持 horizon=1。
"""
#! 注意result的选取, 注意是哪种双分支模式

from typing import Dict

import numpy as np

from UniT.dataset.tactile_representation_dataset import TactileRepresentationDataset
from UniT.dataset.dual_branch_preprocess import preprocess_dual_branch
from UniT.dataset.dual_branch_rgb_gray_ablation import (
    preprocess_rgb_gray_ablation,
)


class DualBranchTactileRepresentationDataset(TactileRepresentationDataset):

    def __init__(self, *args, second_branch_mode="binary_marker",**kwargs):
        requested_horizon = kwargs.get("horizon", 1)

        if requested_horizon != 1:
            raise ValueError(
                "当前双分支 Dataset 只支持 horizon=1，请先在 YAML 中设为 1"
            )

        self.second_branch_mode = second_branch_mode
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:

        # 1. 保留 UniT 原有的采样方式
        data = self.sampler.sample_sequence(idx)

        # 2. 当前只处理第一帧 RGB 图像
        rgb = np.asarray(data["tactile_image"][0])

        # 3. 调用封装好的双分支预处理算法
        result = preprocess_dual_branch(
            rgb_uint8=rgb,
            resized_image_shape=self.resized_image_shape,
            second_branch_mode=self.second_branch_mode,
        )

        # result = preprocess_rgb_gray_ablation(
        #     rgb_uint8=rgb,
        #     resized_image_shape=self.resized_image_shape
        # ) # 消融实验，双分支输入原rgb及灰度图

        return result
