# 双分支表征预训练代码（由 train_vqvae_representation_workspace.py 改写）
# 保留原有Trainer、Callback、学习率、可视化和训练入口的代码风格

if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import hydra
import pathlib
import random
import tqdm
import shutil
from diffusion_policy.workspace.base_workspace import BaseWorkspace
import torchvision
from diffusion_policy.dataset.base_dataset import BaseLowdimDataset
from diffusion_policy.env_runner.base_lowdim_runner import BaseLowdimRunner
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from PIL import Image as PILImage
import argparse, os, sys, datetime, glob, importlib
from omegaconf import OmegaConf
import numpy as np
import torch
from torch.utils.data import random_split, DataLoader, Dataset
import pytorch_lightning as pl
from pytorch_lightning import seed_everything
from pytorch_lightning.trainer import Trainer
from pytorch_lightning.callbacks import ModelCheckpoint, Callback, LearningRateMonitor
from pytorch_lightning.utilities import rank_zero_only
import wandb
import copy
# 【修改1】将原来的单分支 Dataset / VQModel 换成双分支版本
from UniT.dataset.tactile_dual_branch_representation_dataset import DualBranchTactileRepresentationDataset
from UniT.taming.models.vqgan import DualBranchVQModel
from UniT.dataset.representation_wrapper import RepresentationWrapper
from UniT.taming.logging_util import *

OmegaConf.register_new_resolver("eval", eval, replace=True)
class TrainVqvaeDualBranchWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf):
        super().__init__(cfg)

        # set seed
        seed = cfg.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        trainer_config = {}
        trainer_config["gpus"] = cfg.gpus
        # 【修改2】单卡不启用 DDP，多卡才使用 DDP
        if isinstance(cfg.gpus, int): 
            ngpu = cfg.gpus
        else:
            ngpu = len([g for g in str(cfg.gpus).split(',') if g.strip()])
        if ngpu > 1:
            trainer_config["strategy"] = "ddp"
        trainer_config["max_epochs"] = cfg.max_epochs
        trainer_config["accumulate_grad_batches"] = cfg.accumulate_grad_batches
        # 【新增】仅用于 smoke test；正式训练可不写这些配置
        # trainer_config["limit_train_batches"] = cfg.get("limit_train_batches", 1.0)
        # trainer_config["limit_val_batches"] = cfg.get("limit_val_batches", 1.0)
        # trainer_config["num_sanity_val_steps"] = cfg.get("num_sanity_val_steps", 2)

        # configure model
        # 【修改3】去掉旧 Temporal、ContactWeighted 等分支，仅构造双分支 VQModel
        if not cfg.with_vq:
            raise ValueError("双分支实验要求 with_vq: true")
        if cfg.get("use_temporal_transformer", False):
            raise ValueError("本次双分支实验先关闭 Temporal Transformer")
        if cfg.get("use_contact_weighted", False):
            raise ValueError("本次双分支实验先关闭 ContactWeighted 损失")

        model = DualBranchVQModel(**cfg.model)
        name = 'dual_branch_vq'
        print('dual_branch_vq model')
        self.model = model
        # print model size
        print("Model size: {:.2f}M".format(sum(p.numel() for p in model.parameters()) / 1e6))
        now = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
        sys.path.append(os.getcwd())
        parser = argparse.ArgumentParser()
        parser = Trainer.add_argparse_args(parser)
        parser = config_to_parser(cfg.trainer, parser)
        opt, unknown = parser.parse_known_args()

        nowname = now+name+opt.postfix
        logdir = os.path.join("representation_models", nowname)
        ckptdir = os.path.join(logdir, "checkpoints")

        configs = {}
        cli = OmegaConf.from_dotlist(unknown)
        config = OmegaConf.merge(*configs, cli)
        lightning_config = config.pop("lightning", OmegaConf.create())
        trainer_opt = argparse.Namespace(**trainer_config)
        lightning_config.trainer = trainer_config

        # trainer and callbacks
        trainer_kwargs = dict()
        # add callbacks
        default_callbacks_cfg = {}
        default_callbacks_cfg["periodic_checkpoint"] = {
            "target": "UniT.taming.logging_util.PeriodicCheckpointCallback",
            "params": {
                "ckptdir": ckptdir,
                "save_interval": int(cfg.get("save_every", 1)),
                "save_last_n": int(cfg.get("save_last_n", 3)),
                "verbose": True,
            }
        }
        
        callbacks_cfg = lightning_config.get('callbacks') or OmegaConf.create()
        callbacks_cfg = OmegaConf.merge(default_callbacks_cfg, callbacks_cfg)
        trainer_kwargs["callbacks"] = [instantiate_from_config(callbacks_cfg[k]) for k in callbacks_cfg]

        trainer = Trainer.from_argparse_args(trainer_opt, **trainer_kwargs)
        self.trainer = trainer
        self.lightning_config = lightning_config
        self.cpktdir = ckptdir
        self.opt = opt

    # ==================================================
    # 可视化重建图
    # ==================================================
    def visualize_reconstruction(self, data, ckpt_path, num_show=6):
        pass
    # ==================================================

    def run(self):
        cfg = copy.deepcopy(self.cfg)
        lightning_config = self.lightning_config
        opt = self.opt
        # 【修改4】换为双分支 Dataset，保留原有 RepresentationWrapper
        if cfg.datatype != 'key':
            raise ValueError("当前双分支版本只测试 allen_key_gelsight，请设置 datatype: key")
        human_demonstrations_img = DualBranchTactileRepresentationDataset(**cfg.dataset)
        print("[双分支] 训练样本数:", len(human_demonstrations_img))
        if len(human_demonstrations_img) == 0:
            raise RuntimeError("训练数据为空，请检查 dataset_path")
        # 训练前验证 3 个字段，防止 Dataset 接错
        sample = human_demonstrations_img[0]
        for key in ("image", "surface_image", "marker_image"):
            if key not in sample:
                raise KeyError("双分支 Dataset 缺少字段: " + key)
            print("[双分支] {}: {}".format(key, sample[key].shape))
        data = RepresentationWrapper(human_demonstrations_img,cfg)

        # =================================
        # 临时增加, 以后要注释掉
        # =================================
        # self.visualize_reconstruction(
        #     data=data, 
        #     ckpt_path="/mnt/nvme0n1/home/mmm/projects/UniT/representation_models/2026-09-18T09-33-05temporal_vq/checkpoints/checkpoint-epoch=29.ckpt",
        #     num_show=6
        # )
        # return
        # ==================================

        bs, base_lr = cfg.batch_size, cfg.base_learning_rate
        if bs != cfg.dataloader.batch_size:
            raise ValueError("cfg.batch_size 必须与 dataloader.batch_size 一致")
        # ngpu 在 __init__ 已按原 gpus 配置计算，兼容 '0'、'0,1' 和整数 1
        gpus = lightning_config.trainer.gpus
        ngpu = gpus if isinstance(gpus, int) else len([g for g in str(gpus).split(',') if g.strip()])
        accumulate_grad_batches = lightning_config.trainer.get('accumulate_grad_batches', 1)
        self.model.learning_rate = accumulate_grad_batches * ngpu * bs * base_lr
        print("Setting learning rate to {:.2e} = {} (accumulate_grad_batches) * {} (num_gpus) * {} (batchsize) * {:.2e} (base_lr)".format(
            self.model.learning_rate, accumulate_grad_batches, ngpu, bs, base_lr))

        if opt.train:
            try:
                # 【修改5】只调用一次 fit；禁止加载旧 ContactWeighted / Temporal checkpoint
                resume_ckpt = cfg.get("resume_ckpt", None)
                if resume_ckpt:
                    if not os.path.isfile(str(resume_ckpt)):
                        raise FileNotFoundError("resume_ckpt 不存在: " + str(resume_ckpt))
                    print("[双分支] 从同结构 checkpoint 继续训练:", resume_ckpt)
                    self.trainer.fit(self.model, data, ckpt_path=str(resume_ckpt))
                else:
                    print("[双分支] 从头训练")
                    self.trainer.fit(self.model, data)
            except Exception:
                raise
        if not opt.no_test and not self.trainer.interrupted:
            self.trainer.test(self.model, data) # 测试

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name="vqvae_representation_dual_branch_smoke")
def main(cfg):
    workspace = TrainVqvaeDualBranchWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()
