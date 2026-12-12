# 下游任务训练代码

if __name__ == "__main__":
    import sys
    import os
    import pathlib

    ROOT_DIR = str(pathlib.Path(__file__).parent.parent.parent)
    sys.path.append(ROOT_DIR)
    os.chdir(ROOT_DIR)

import os
import hydra
import torch
from omegaconf import OmegaConf
import pathlib
from torch.utils.data import DataLoader
import copy
import random
import wandb
import tqdm
import numpy as np
import torch.nn as nn
import shutil
from diffusion_policy.workspace.base_workspace import BaseWorkspace
from diffusion_policy.dataset.base_dataset import BaseImageDataset
from diffusion_policy.common.checkpoint_util import TopKCheckpointManager
from diffusion_policy.common.json_logger import JsonLogger
from diffusion_policy.common.pytorch_util import dict_apply, optimizer_to
from diffusion_policy.model.common.lr_scheduler import get_scheduler
from torch.utils.tensorboard import SummaryWriter

OmegaConf.register_new_resolver("eval", eval, replace=True)

class TrainVqvaePerceptionWorkspace(BaseWorkspace):
    include_keys = ['global_step', 'epoch']

    def __init__(self, cfg: OmegaConf, output_dir=None):
        super().__init__(cfg, output_dir=output_dir)

        # set seed
        seed = cfg.training.seed
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)

        # configure model
        self.model: nn.modules= hydra.utils.instantiate(cfg.model)

        # configure training state
        self.optimizer = hydra.utils.instantiate(
            cfg.optimizer, params=[p for p in self.model.parameters() if p.requires_grad])
        # self.optimizer = hydra.utils.instantiate(
        #     cfg.optimizer,
        #     params=[
        #         p for p in self.model.parameters()
        #         if p.requires_grad
        #     ]
        # )

        assert cfg.training.seed in (2026, 42)
        assert cfg.training.num_epochs >= 100 and cfg.training.val_every == 10
        assert cfg.training.max_train_steps is None and cfg.training.max_val_steps is None
        assert cfg.model.freeze_encoder and not cfg.training.resume
        assert not any(p.requires_grad for p in self.model.vqgan.parameters())
        print("[Classification UniT baseline copy3] Frozen RGB single encoder; trainable head parameters:",
              sum(p.numel() for p in self.model.parameters() if p.requires_grad), flush=True)
        # configure training state
        self.global_step = 0
        self.epoch = 0

    def run(self):
        cfg = copy.deepcopy(self.cfg)

        # resume training
        if cfg.training.resume:
            lastest_ckpt_path = self.get_checkpoint_path()
            if lastest_ckpt_path.is_file():
                print(f"Resuming from checkpoint {lastest_ckpt_path}")
                self.load_checkpoint(path=lastest_ckpt_path)

        # configure dataset
        dataset: BaseImageDataset
        dataset = hydra.utils.instantiate(cfg.task.dataset)

        assert isinstance(dataset, BaseImageDataset)
        train_dataloader = DataLoader(dataset, **cfg.dataloader)

        # configure validation dataset
        val_dataset = dataset.get_validation_dataset()
        val_dataloader = DataLoader(val_dataset, **cfg.val_dataloader)


        # configure lr scheduler
        lr_scheduler = get_scheduler(
            cfg.training.lr_scheduler,
            optimizer=self.optimizer,
            num_warmup_steps=cfg.training.lr_warmup_steps,
            num_training_steps=(
                len(train_dataloader) * cfg.training.num_epochs) \
                    // cfg.training.gradient_accumulate_every,
            last_epoch=self.global_step-1
        )



        # configure logging
        wandb_run = wandb.init(
            dir=str(self.output_dir),
            config=OmegaConf.to_container(cfg, resolve=True),
            **cfg.logging
        )
        wandb.config.update(
            {
                "output_dir": self.output_dir,
            }
        )

        # configure checkpoint
        topk_manager = TopKCheckpointManager(
            save_dir=os.path.join(self.output_dir, 'checkpoints'),
            **cfg.checkpoint.topk
        )

        # device transfer
        device = torch.device(cfg.training.device)
        self.model.to(device)
        optimizer_to(self.optimizer, device)

        # save batch for sampling
        train_sampling_batch = None

        # 添加tensorboard
        tb_writer = SummaryWriter(log_dir=os.path.join(self.output_dir, "tensorboard"))

        # training loop
        log_path = os.path.join(self.output_dir, 'logs.json.txt')
        with JsonLogger(log_path) as json_logger:
            for local_epoch_idx in range(cfg.training.num_epochs):

                # 新增：切换为训练模式
                self.model.train()
                # Keep the frozen original RGB representation in eval; the head stays in train.
                self.model.vqgan.eval()

                step_log = dict()
                # ========= train for this epoch ==========
                train_losses = list()
                with tqdm.tqdm(train_dataloader, desc=f"Training epoch {self.epoch}", 
                        leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                    for batch_idx, batch in enumerate(tepoch):
                        # device transfer
                        batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                        if train_sampling_batch is None:
                            train_sampling_batch = batch

                        # compute loss
                        raw_loss, _, _ = self.model.compute_loss(batch)
                        accum_steps = cfg.training.gradient_accumulate_every
                        loss = raw_loss / accum_steps 
                        loss.backward() # 会对梯度进行累积, 不更新

                        # step optimizer 这里解决的是因为梯度累积导致应该何时更新的问题，但是还是有缺点
                        is_last_batch = (batch_idx == len(train_dataloader) - 1)
                        should_step = (((batch_idx + 1) % accum_steps == 0) or is_last_batch)
                        if should_step:
                            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0, norm_type=2) # 梯度裁剪, 防止梯度爆炸
                            self.optimizer.step()
                            self.optimizer.zero_grad()
                            lr_scheduler.step()
                            if self.global_step == 0:
                                assert torch.isfinite(raw_loss)
                                assert not self.model.vqgan.training
                                assert all(p.grad is None for p in self.model.vqgan.parameters())
                                import json
                                with open(os.path.join(self.output_dir, "startup_status.json"), "x") as f:
                                    json.dump(dict(status="running", first_batch_loss=raw_loss.item(),
                                                   device=str(device), seed=int(cfg.training.seed),
                                                   model_module=type(self.model).__module__,
                                                   dataset_module=type(dataset).__module__,
                                                   workspace_module=type(self).__module__,
                                                   encoder_frozen=True, encoder_eval=True,
                                                   input_mode="rgb_single_encoder",
                                                   checkpoint=str(cfg.model.vq_model_config.ckpt_path)), f, indent=2)
                                print("[STARTUP_OK] first training batch completed on", device,
                                      "loss=", raw_loss.item(), "encoder frozen/eval; original RGB single-encoder path active", flush=True)
                        
                        # logging
                        raw_loss_cpu = raw_loss.item()
                        tepoch.set_postfix(loss=raw_loss_cpu, refresh=False)
                        train_losses.append(raw_loss_cpu)
                        step_log = {
                            'train_loss': raw_loss_cpu,
                            'global_step': self.global_step,
                            'epoch': self.epoch,
                            'lr': lr_scheduler.get_last_lr()[0]
                        }
                        # 通过tensorboard记录数据
                        tb_writer.add_scalar("train/loss_step", raw_loss_cpu, self.global_step)
                        tb_writer.add_scalar("train/lr", lr_scheduler.get_last_lr()[0], self.global_step)

                        is_last_batch = (batch_idx == (len(train_dataloader)-1))
                        if not is_last_batch:
                            # log of last step is combined with validation and rollout
                            wandb_run.log(step_log, step=self.global_step)
                            json_logger.log(step_log)
                            self.global_step += 1

                        if (cfg.training.max_train_steps is not None) \
                            and batch_idx >= (cfg.training.max_train_steps-1):
                            break

                # at the end of each epoch
                # replace train_loss with epoch average
                train_loss = np.mean(train_losses)
                step_log['train_loss'] = train_loss
                # 通过tensorboard记录数据
                tb_writer.add_scalar("train/loss_epoch", train_loss, self.epoch)

                # run validation
                if (self.epoch % cfg.training.val_every) == 0:

                    # 新增：切换为验证模式
                    self.model.eval()

                    with torch.no_grad():
                        val_losses = list()
                        val_linear_losses = list()
                        val_rotation_losses = list()
                        val_correct_sum = 0.0
                        val_sample_count = 0
                        val_classification_loss_sum = 0.0

                        # 为了看每类的准确率
                        if cfg.model.get("task_type", "3Dpose") == "classification":
                            num_classes = int(cfg.model.num_classes)
                            val_class_correct = np.zeros(num_classes, dtype=np.int64)
                            val_class_total = np.zeros(num_classes, dtype=np.int64)
                        # 为了看三个方向的绝对误差、平方误差、验证样本数、标准化MSE的累计值
                        if cfg.model.get("task_type", "3Dpose") == "force_regression":
                            force_abs_sum = torch.zeros(3, device=device, dtype=torch.float64)
                            force_sq_sum = torch.zeros(3, device=device, dtype=torch.float64)
                            force_sample_count = 0
                            force_loss_sum = 0.0

                        with tqdm.tqdm(val_dataloader, desc=f"Validation epoch {self.epoch}", 
                                leave=False, mininterval=cfg.training.tqdm_interval_sec) as tepoch:
                            for batch_idx, batch in enumerate(tepoch):
                                batch = dict_apply(batch, lambda x: x.to(device, non_blocking=True))
                                
                                if cfg.model.get("task_type", "3Dpose") == "classification": # 该任务根据不同的模型结构进行了判断, 是因为除了loss还有别的信息要记录
                                    labels = batch["label"].long().view(-1)
                                    # Dual-Branch
                                    if "surface_image" in batch and "marker_image" in batch:
                                        logits = self.model(
                                            batch["surface_image"],
                                            batch["marker_image"]
                                        )
                                    # 原始 UniT
                                    else:
                                        logits = self.model(batch["image"])

                                    # 与原 compute_loss 完全相同的分类损失
                                    loss = torch.nn.functional.cross_entropy(logits, labels)

                                    predictions = logits.argmax(dim=1)
                                    correct = predictions == labels
                                    linear_loss = correct.float().mean()
                                    rotation_loss = loss.new_zeros(())
                                    labels_np = labels.cpu().numpy()
                                    predictions_np = predictions.cpu().numpy()
                                    correct_np = labels_np == predictions_np

                                    # 统计总体 Accuracy
                                    val_correct_sum += int(correct_np.sum())
                                    val_sample_count += len(labels_np)
                                    val_classification_loss_sum += loss.item() * len(labels_np)
                                    # 统计每个类别的样本数
                                    val_class_total += np.bincount(labels_np, minlength=num_classes)
                                    # 统计每个类别预测正确的样本数
                                    val_class_correct += np.bincount(labels_np[correct_np], minlength=num_classes)
                                
                                elif cfg.model.get("task_type", "3Dpose") == "force_regression": # 该任务根据不同的模型结构进行了判断, 是因为除了loss还有别的信息要记录
                                    target = batch["force"].float()
                                    # 根据输入判断原始 UniT 还是 Dual-Branch
                                    if "surface_image" in batch and "marker_image" in batch:
                                        pred_normalized = self.model(batch["surface_image"], batch["marker_image"])
                                    else:
                                        pred_normalized = self.model(batch["image"])

                                    # 标准化后的真实标签
                                    target_normalized = (target - self.model.force_mean) / self.model.force_std
                                    # 与训练时相同的标准化 MSE
                                    loss = torch.nn.functional.mse_loss(pred_normalized, target_normalized)

                                    linear_loss = loss.new_zeros(())
                                    rotation_loss = loss.new_zeros(())

                                    # 将模型预测恢复到原始力值尺度
                                    pred_force = (pred_normalized * self.model.force_std + self.model.force_mean)
                                    # 计算原始尺度误差
                                    error = (pred_force - target).double()

                                    batch_size = target.shape[0]
                                    force_abs_sum += error.abs().sum(dim=0)
                                    force_sq_sum += error.square().sum(dim=0)
                                    force_sample_count += batch_size
                                    force_loss_sum += loss.item() * batch_size

                                else:
                                    # 3D、6D保持不变
                                    loss, linear_loss, rotation_loss = (self.model.compute_loss(batch))

                                val_losses.append(loss)
                                val_linear_losses.append(linear_loss)
                                val_rotation_losses.append(rotation_loss)
                                if (cfg.training.max_val_steps is not None) \
                                    and batch_idx >= (cfg.training.max_val_steps-1):
                                    break
                        if len(val_losses) > 0:
                            val_loss = torch.mean(torch.tensor(val_losses)).item()
                            val_linear_loss = torch.mean(torch.tensor(val_linear_losses)).item()
                            val_rotation_loss = torch.mean(torch.tensor(val_rotation_losses)).item()
                            # log epoch average validation loss
                            if "task_type" in cfg.model:
                                if cfg.model.task_type == "classification":
                                    step_log['val_loss'] = val_loss
                                    # step_log['accuracy'] = val_linear_loss
                                    step_log['accuracy'] = val_correct_sum / val_sample_count # 不能简单的按batch求平均
                                    step_log['val_loss_sample_weighted'] = val_classification_loss_sum / val_sample_count
                                    step_log['val_sample_count'] = int(val_sample_count)
                                    step_log['val_correct_count'] = int(val_correct_sum)
                                    
                                    class_names = [
                                        "column", "cuboid", "dots",
                                        "edge", "hexagon", "moon",
                                        "ring", "triangles", "wave"
                                    ]
                                    class_acc_list = []
                                    for i, name in enumerate(class_names):
                                        total = int(val_class_total[i])
                                        correct = int(val_class_correct[i])
                                        step_log[f"val_class_count_{name}"] = total
                                        if total == 0:
                                            continue
                                        acc = correct / total
                                        class_acc_list.append(acc)
                                        step_log[f"val_class_accuracy_{name}"] = acc
                                        tb_writer.add_scalar(
                                            f"val/class_accuracy/{name}",
                                            acc,
                                            self.epoch
                                        )
                                    if len(class_acc_list) == num_classes:
                                        macro_accuracy = float(np.mean(class_acc_list))
                                        step_log["val_macro_accuracy"] = macro_accuracy
                                        tb_writer.add_scalar(
                                            "val/macro_accuracy",
                                            macro_accuracy,
                                            self.epoch
                                        )
                                    else:
                                        print(
                                            f"警告：当前验证只包含 {len(class_acc_list)}/"
                                            f"{num_classes} 个类别，不计算9类Macro Accuracy"
                                        )

                                    tb_writer.add_scalar("val/loss", val_loss, self.epoch)
                                    # tb_writer.add_scalar("val/accuracy", val_linear_loss, self.epoch)
                                    tb_writer.add_scalar("val/accuracy", step_log["accuracy"], self.epoch)
                                    tb_writer.add_scalar("val/loss_sample_weighted", step_log["val_loss_sample_weighted"], self.epoch)
                                
                                elif cfg.model.task_type == "force_regression":
                                    if force_sample_count == 0:
                                        raise RuntimeError("验证集为空")
                                    mae = force_abs_sum / force_sample_count # 误差绝对值的平均
                                    rmse = torch.sqrt(force_sq_sum / force_sample_count) # 误差平方的平均再开方(MSE开方)
                                    overall_rmse = torch.sqrt(force_sq_sum.sum() / (3 * force_sample_count))

                                    # 标准化 MSE，按样本加权汇总
                                    step_log["val_loss"] = (force_loss_sum / force_sample_count)
                                    # 原始尺度的综合 RMSE
                                    step_log["val_rmse"] = overall_rmse.item()

                                    tb_writer.add_scalar("val/loss", step_log["val_loss"], self.epoch)
                                    tb_writer.add_scalar("val/rmse", step_log["val_rmse"], self.epoch)

                                    for i, axis in enumerate(("fx", "fy", "fz")):
                                        step_log[f"val_mae_{axis}"] = mae[i].item()
                                        step_log[f"val_rmse_{axis}"] = rmse[i].item()
                                        tb_writer.add_scalar(f"val/mae_{axis}", mae[i].item(), self.epoch)
                                        tb_writer.add_scalar(f"val/rmse_{axis}", rmse[i].item(), self.epoch)

                                elif cfg.model.task_type == "6Dpose":
                                    step_log['val_loss'] = val_loss
                                    step_log['val_linear_loss'] = val_linear_loss
                                    step_log['val_rotation_loss'] = val_rotation_loss
                                    tb_writer.add_scalar("val/loss", val_loss, self.epoch)
                                    tb_writer.add_scalar("val/linear_loss", val_linear_loss, self.epoch)
                                    tb_writer.add_scalar("val/rotation_loss", val_rotation_loss, self.epoch)
                            else:
                                step_log['val_loss'] = val_loss
                                tb_writer.add_scalar("val/loss", val_loss, self.epoch)

                # checkpoint
                if (self.epoch % cfg.training.checkpoint_every) == 0:
                    # checkpointing
                    if cfg.checkpoint.save_last_ckpt:
                        self.save_checkpoint()
                    if cfg.checkpoint.save_last_snapshot:
                        self.save_snapshot()

                    # sanitize metric names
                    metric_dict = dict()
                    for key, value in step_log.items():
                        new_key = key.replace('/', '_')
                        metric_dict[new_key] = value
                    
                    # We can't copy the last checkpoint here
                    # since save_checkpoint uses threads.
                    # therefore at this point the file might have been empty!
                    monitor_key = cfg.checkpoint.topk.monitor_key
                    # 只有当前轮次产生了目标评价指标，
                    # 才尝试更新最佳模型
                    if monitor_key in metric_dict:
                        topk_ckpt_path = topk_manager.get_ckpt_path(metric_dict)
                        if topk_ckpt_path is not None:
                            self.save_checkpoint(path=topk_ckpt_path)

                # end of epoch
                # log of last step is combined with validation and rollout
                wandb_run.log(step_log, step=self.global_step)
                json_logger.log(step_log)
                self.global_step += 1
                self.epoch += 1

        tb_writer.close()
        if self._saving_thread is not None:
            self._saving_thread.join()
        from UniT.utils.downstream_metrics import summarize_weighted_classification as summarize
        summarize(log_path, os.path.join(self.output_dir, "last10_summary.json"),
                  expected_final_epoch=cfg.training.num_epochs - 1)
        print("[TRAINING_COMPLETE] last 10 validation summary saved", flush=True)

@hydra.main(
    version_base=None,
    config_path=str(pathlib.Path(__file__).parent.parent.joinpath("config")), 
    config_name="vqvae_perception_clf_baseline")
def main(cfg):
    workspace = TrainVqvaePerceptionWorkspace(cfg)
    workspace.run()

if __name__ == "__main__":
    main()