# 进行下游任务的模型 被单分支调用(TacVerse没用这个)
#! 注意模型的选取, 注意原dual_branch和surface_only/marker_only的latent选取

from typing import Dict
import torch
import torch.nn as nn
from UniT.taming.models.vqgan import VQModel, TemporalVQModel, DualBranchVQModel
from UniT.model.tactile.utils import quaternion_angle_loss
from UniT.model.tactile.utils import ConvPoolingHead
from UniT.model.tactile.utils import MlpHead
import copy

class VqvaePerception(nn.Module):
    def __init__(self, 
            vq_model_config,
            latent_shape=[3,28,28],
            freeze_encoder=True,
            task_type='3Dpose',
            num_classes=None,
            use_temporal_transformer=False,
            use_temporal_fusion=False,
            force_mean=None, # 用于TacVerse Force Regression
            force_std=None
        ):
        super().__init__()
        # self.vqgan = VQModel(**vq_model_config)
        vq_cfg = copy.deepcopy(vq_model_config)
        ckpt_path = vq_cfg.pop("ckpt_path", None)
        if use_temporal_transformer:
            self.vqgan = TemporalVQModel(**vq_cfg)
        else:
            self.vqgan = VQModel(**vq_cfg)
        if ckpt_path is not None:
            self.vqgan.init_from_ckpt(ckpt_path)

        self.task_type = task_type

        if task_type == "force_regression":
            if force_mean is None or force_std is None:
                raise ValueError("力回归必须提供 force_mean 和 force_std")
            mean = torch.as_tensor(force_mean, dtype=torch.float32).reshape(1, 3)
            std = torch.as_tensor(force_std, dtype=torch.float32).reshape(1, 3)
            
            if not torch.isfinite(mean).all():
                raise ValueError("force_mean 包含非法数值")
            if not torch.isfinite(std).all() or (std <= 0).any():
                raise ValueError("force_std 必须为有限正数")
            
            self.register_buffer("force_mean", mean)
            self.register_buffer("force_std", std)

        self.use_temporal_transformer=use_temporal_transformer # 还是通过yaml传递
        self.use_temporal_fusion=use_temporal_fusion

        if freeze_encoder:
            for param in self.vqgan.parameters():
                param.requires_grad = False

        self.conv_pooling_head = ConvPoolingHead(latent_shape[0])
        
        conv_output_dim = self.conv_pooling_head(
            torch.randn(1, latent_shape[0], latent_shape[1], latent_shape[2])
        ).shape[1]
        
        if task_type == '6Dpose':
            self.mlp_head = MlpHead(conv_output_dim, output_dim=7)
        elif task_type == 'classification':
            assert num_classes is not None, "num_classes must be specified for classification task"
            self.mlp_head = MlpHead(conv_output_dim, output_dim=num_classes)
        elif task_type == '3Dpose':
            self.mlp_head = MlpHead(conv_output_dim, output_dim=4)
        elif task_type == "force_regression":
            self.mlp_head = MlpHead(conv_output_dim, output_dim=3)
        else:
            raise ValueError(f"Unknown task type: {task_type}")

    def forward(self, image):
        # batch: B H W C
        if (self.use_temporal_transformer and not self.use_temporal_fusion and image.ndim == 5):
            # 消融实验：仍然使用同一个 T=4 数据集，
            # 但 representation 只看最后一帧
            image = image[:, -1]
        tactile_feature = self.vqgan.to_latent(self.vqgan.get_input({'image': image}, 'image'))
        tactile_feature = self.conv_pooling_head(tactile_feature)
        output = self.mlp_head(tactile_feature)
        return output

    def compute_loss(self, batch: Dict[str, torch.Tensor]):
        image = batch['image']
        y_hat = self.forward(image)
        
        if self.task_type == '6Dpose':
            y = batch['6Dpose']
            position_loss = torch.nn.functional.mse_loss(y_hat[:, :3], y[:, :3])
            position_error = torch.nn.functional.l1_loss(y_hat[:, :3], y[:, :3])
            rotation_loss = quaternion_angle_loss(y_hat[:, 3:], y[:, 3:])
            
            total_loss = 1000 * position_loss + rotation_loss
            # training loss, position error, rotation error
            return total_loss, position_error, rotation_loss
            
        elif self.task_type == 'classification':
            y = batch['label']
            classification_loss = torch.nn.functional.cross_entropy(y_hat, y)
            accuracy = (y_hat.argmax(dim=1) == y).float().mean()
            # classification loss, accuracy, dummy loss
            return classification_loss, accuracy, torch.tensor(0.0).to(y_hat.device)
        elif self.task_type == '3Dpose':
            y = batch['3Dpose']
            loss = quaternion_angle_loss(y_hat, y)
            # angle loss/error, dummy loss, dummy loss
            return loss, torch.tensor(0.0).to(y_hat.device), torch.tensor(0.0).to(y_hat.device)
        elif self.task_type == "force_regression":
            # 原始力标签 [B,3]
            y = batch["force"].float()
            # 使用训练集统计量标准化
            y_normalized = (y - self.force_mean) / self.force_std
            # y_hat 是回归头输出的标准化力值
            loss = torch.nn.functional.mse_loss(y_hat, y_normalized)
            zero = loss.new_zeros(())
            return loss, zero, zero


"""双分支 UniT 的3D、6D姿态估计下游模型。"""
class DualBranchVqvaePerception(nn.Module):

    def __init__(
        self,
        vq_model_config,
        latent_shape=(3, 16, 20),
        freeze_encoder=True,
        task_type="3Dpose",
        num_classes=None,
        force_mean=None, # 用于TacVerse Force Regression
        force_std=None
    ):
        super().__init__()

        if task_type not in ("3Dpose", "6Dpose", "classification", "force_regression"):
            raise ValueError(f"不支持的任务类型: {task_type}")

        if task_type == "classification":
            if num_classes is None or num_classes <= 1:
                raise ValueError("分类任务必须指定有效的 num_classes")

        self.task_type = task_type

        if task_type == "force_regression":
            if force_mean is None or force_std is None:
                raise ValueError("力回归必须提供 force_mean 和 force_std")
            mean = torch.as_tensor(force_mean, dtype=torch.float32).reshape(1, 3)
            std = torch.as_tensor(force_std, dtype=torch.float32).reshape(1, 3)
            
            if not torch.isfinite(mean).all():
                raise ValueError("force_mean 包含非法数值")
            if not torch.isfinite(std).all() or (std <= 0).any():
                raise ValueError("force_std 必须为有限正数")
            
            self.register_buffer("force_mean", mean)
            self.register_buffer("force_std", std)

        self.freeze_encoder = bool(freeze_encoder)

        # 1. 创建与预训练一致的双分支模型
        vq_cfg = copy.deepcopy(dict(vq_model_config))
        ckpt_path = vq_cfg.pop("ckpt_path", None)

        if not ckpt_path:
            raise ValueError("必须提供双分支预训练checkpoint")

        self.vqgan = DualBranchVQModel(**vq_cfg)

        # 2. 严格加载双分支预训练权重
        ckpt = torch.load(ckpt_path, map_location="cpu")

        self.vqgan.load_state_dict(
            ckpt["state_dict"],
            strict=True
        )

        print("[双分支] 预训练权重加载成功:", ckpt_path)

        # 3. 冻结整个预训练表征网络
        if self.freeze_encoder:
            self.vqgan.requires_grad_(False)
            self.vqgan.eval()

        # 4. 原 UniT 的下游预测头
        self.conv_pooling_head = ConvPoolingHead(latent_shape[0])

        with torch.no_grad():
            dummy = torch.zeros(1, *latent_shape)
            conv_output_dim = self.conv_pooling_head(dummy).shape[1]

        if task_type == "3Dpose":
            output_dim = 4
        elif task_type == "6Dpose":
            output_dim = 7
        elif task_type == "classification":
            output_dim = num_classes
        elif task_type == "force_regression":
            output_dim = 3 
        self.mlp_head = MlpHead(
            conv_output_dim,
            output_dim=output_dim
        )

    # def train(self, mode=True):
    #     super().train(mode)

    #     # 外部进入训练模式时，冻结的表征仍保持eval状态
    #     if self.freeze_encoder:
    #         self.vqgan.eval()

    #     return self

    def forward(self, surface_image, marker_image):

        # Dataset返回BHWC，转换成BCHW
        surface = self.vqgan.get_input(
            {self.vqgan.surface_key: surface_image},
            self.vqgan.surface_key
        )

        marker = self.vqgan.get_input(
            {self.vqgan.marker_key: marker_image},
            self.vqgan.marker_key
        )

        # 使用预训练的双分支融合特征
        if self.freeze_encoder:
            with torch.no_grad():
                # Surface + Marker
                # latent = self.vqgan.to_latent(surface, marker)
                # Surface-only
                # latent = self.vqgan.quant_conv(self.vqgan.encoder(surface))
                # Marker-only
                latent = self.vqgan.quant_conv(self.vqgan.marker_encoder(marker))
        else:
            # Surface + Marker
            # latent = self.vqgan.to_latent(surface, marker)
            # Surface-only
            # latent = self.vqgan.quant_conv(self.vqgan.encoder(surface))
            # Marker-only
            latent = self.vqgan.quant_conv(self.vqgan.marker_encoder(marker))

        # 训练3D姿态预测头
        feature = self.conv_pooling_head(latent)
        output = self.mlp_head(feature)

        return output

    
    def compute_loss(self, batch):

        # 两种任务共用双分支表征
        y_hat = self.forward(
            batch["surface_image"],
            batch["marker_image"]
        )

        # 3D姿态估计
        if self.task_type == "3Dpose":
            y = batch["3Dpose"]
            loss = quaternion_angle_loss(y_hat, y)
            zero = loss.new_zeros(())
            return loss, zero, zero

        # 6D姿态估计
        elif self.task_type == "6Dpose":
            y = batch["6Dpose"]
            # 前3维：位置
            position_loss = torch.nn.functional.mse_loss(y_hat[:, :3], y[:, :3])
            position_error = torch.nn.functional.l1_loss(y_hat[:, :3], y[:, :3])

            # 后4维：旋转四元数
            rotation_loss = quaternion_angle_loss(y_hat[:, 3:], y[:, 3:])

            # 保持原始UniT的6D损失
            total_loss = (1000 * position_loss + rotation_loss)

            return (
                total_loss,
                position_error,
                rotation_loss
            )

        elif self.task_type == "classification":

            y = batch["label"].long().view(-1)

            classification_loss = (
                torch.nn.functional.cross_entropy(y_hat, y)
            )

            accuracy = (
                y_hat.argmax(dim=1) == y
            ).float().mean()

            return (
                classification_loss,
                accuracy,
                classification_loss.new_zeros(())
            )

        elif self.task_type == "force_regression":
            # 原始力标签 [B,3]
            y = batch["force"].float()
            # 使用训练集统计量标准化
            y_normalized = (y - self.force_mean) / self.force_std
            # y_hat 是回归头输出的标准化力值
            loss = torch.nn.functional.mse_loss(y_hat, y_normalized)
            zero = loss.new_zeros(())
            return loss, zero, zero

        else:
            raise ValueError(
                f"不支持的任务类型: {self.task_type}"
            )

