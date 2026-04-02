from pathlib import Path
import logging
import pytorch_lightning as pl
import hydra
from pytorch_lightning.loggers import TensorBoardLogger
import torch
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from thop import profile
from cross_view_transformer.common import setup_config, setup_experiment, load_backbone
from cross_view_transformer.callbacks.gitdiff_callback import GitDiffCallback
from cross_view_transformer.callbacks.visualization_callback import VisualizationCallback
import copy
from thop import profile, clever_format

log = logging.getLogger(__name__)

CONFIG_PATH = Path("/home/cylunbu/cross_view_transformers/config")
CONFIG_NAME = 'config.yaml'

import time
from collections import deque
from pytorch_lightning.callbacks import Callback

class ValFPSCallback(Callback):
    def __init__(self, start_iter=100, end_iter=600):
        super().__init__()
        self.start_iter = start_iter
        self.end_iter = end_iter

    def on_validation_epoch_start(self, trainer, pl_module):
        self.iter_times = []
        self.total_samples = 0
        self.global_iter = 0  # 记录验证batch的全局计数

    def on_validation_batch_start(self, trainer, pl_module, batch, batch_idx, dataloader_idx=0):
        self.start_t = time.time()

    def on_validation_batch_end(self, trainer, pl_module, outputs, batch, batch_idx, dataloader_idx=0):
        end_t = time.time()
        self.global_iter += 1

        # 只记录第 start_iter 到 end_iter 范围内的batch
        if self.start_iter <= self.global_iter < self.end_iter:
            self.iter_times.append(end_t - self.start_t)
            batch_size = batch['image'].shape[0]  # 假设batch里有'image'键
            self.total_samples += batch_size

    def on_validation_epoch_end(self, trainer, pl_module):
        num_iters = len(self.iter_times)
        if num_iters == 0:
            print(f"[Validation] No batches recorded between iter {self.start_iter} and {self.end_iter}.")
            return

        total_time = sum(self.iter_times)
        global_samples = self.total_samples

        fps = global_samples / total_time
        latency_ms = (total_time / global_samples) * 1000

        print(f"[Validation - Iters {self.start_iter} to {self.end_iter}] FPS: {fps:.2f} samples/sec | "
              f"Latency: {latency_ms:.2f} ms/sample")



def maybe_resume_training(experiment):
    save_dir = Path(experiment.save_dir).resolve()
    checkpoints = list(save_dir.glob(f'**/{experiment.uuid}/checkpoints/*.ckpt'))

    log.info(f'Searching {save_dir}.')

    if not checkpoints:
        return None

    log.info(f'Found {checkpoints[-1]}.')

    return checkpoints[-1]

@hydra.main(config_path=CONFIG_PATH, config_name=CONFIG_NAME)
def main(cfg):
    setup_config(cfg)
    pl.seed_everything(cfg.experiment.seed, workers=True)
    Path(cfg.experiment.save_dir).mkdir(exist_ok=True, parents=False)

    # Create and load model/data
    model_module, data_module, viz_fn = setup_experiment(cfg)

    # Optionally load model
    ckpt_path = '/home/cylunbu/cross_view_transformers/logs/cross_view_transformers_test/vec polar0.2 150000/checkpoints/model-v1.ckpt'
    if ckpt_path is not None:
        model_module.backbone = load_backbone(ckpt_path)

    # 参数量
    total_params = sum(p.numel() for p in model_module.parameters() if p.requires_grad)
    print(f"Model total trainable parameters: {total_params / 1e6:.3f} M")

    # ---- 在 main() 内计算 FLOPs ----
    data_module.setup(stage="validate")
    sample_batch = next(iter(data_module.val_dataloader()))

    model_module.eval()

    # 使用 deepcopy 生成副本，避免 thop 修改原模型的属性
    model_copy = copy.deepcopy(model_module)

    # thop 计算 FLOPs 和参数量
    flops, params = profile(model_copy, inputs=(sample_batch,), verbose=False)
    flops_str, params_str = clever_format([flops, params], "%.3f")
    print(f"FLOPs: {flops_str}, Params: {params_str}")

    # Loggers and callbacks
    logger = pl.loggers.WandbLogger(
        save_dir=cfg.experiment.save_dir,
        name=cfg.experiment.project,
        version=cfg.experiment.uuid
    )
    callbacks = [
        VisualizationCallback(viz_fn, cfg.experiment.log_image_interval),
        ValFPSCallback(start_iter=100, end_iter=600),
    ]

    # Validate
    trainer = pl.Trainer(
        logger=logger,
        callbacks=callbacks,
        strategy=DDPStrategy(find_unused_parameters=False),
        **cfg.trainer
    )
    trainer.validate(model_module, datamodule=data_module, ckpt_path=ckpt_path)




if __name__ == '__main__':
    main()