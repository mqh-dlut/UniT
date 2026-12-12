
"""
双分支 3D、6D 姿态估计 Dataset
继承原始TactilePerceptionDataset
早期双分支3D、6D、消融实验
"""
#! 注意result的选取


import numpy as np

from UniT.dataset.tactile_perception_dataset import (
    TactilePerceptionDataset
)

from UniT.dataset.dual_branch_preprocess import (
    preprocess_dual_branch
)
from UniT.dataset.dual_branch_rgb_gray_ablation import (
    preprocess_rgb_gray_ablation,
)

class DualBranchTactilePerceptionDataset(TactilePerceptionDataset):

    def __init__(self, *args, second_branch_mode="binary_marker", **kwargs):

        if kwargs.get("horizon", 1) != 1:
            raise ValueError(
                "双分支下游任务暂时只支持 horizon=1"
            )

        data_type = kwargs.get("data_type", "3Dpose")

        if data_type not in ("3Dpose", "6Dpose"):
            raise ValueError(
                f"不支持的数据类型: {data_type}"
            )

        self.second_branch_mode = second_branch_mode
        super().__init__(*args, **kwargs)

    def __getitem__(self, idx):

        # 使用原始采样器
        data = self.sampler.sample_sequence(idx)

        # 根据任务类型选择原始图像和姿态标签
        if self.data_type == "3Dpose":
            image_key = "tactile_image"
            pose_key = "3Dpose"

        elif self.data_type == "6Dpose":
            image_key = "tactile_left_image"
            pose_key = "6Dpose"

        else:
            raise ValueError(
                f"不支持的数据类型: {self.data_type}"
            )

        # 读取原始uint8 RGB图像
        rgb = np.asarray(data[image_key][0])

        # 调用与预训练相同的双分支预处理
        result = preprocess_dual_branch(
            rgb_uint8=rgb,
            resized_image_shape=self.resized_image_shape,
            second_branch_mode=self.second_branch_mode
        )
        # result = preprocess_rgb_gray_ablation(
        #     rgb_uint8=rgb,
        #     resized_image_shape=self.resized_image_shape
        # ) # 消融实验，双分支输入原rgb及灰度图

        # 读取对应的姿态标签
        pose = np.asarray(
            data[pose_key][0],
            dtype=np.float32
        )

        result[pose_key] = pose.copy()

        return result

