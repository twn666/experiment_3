import pytorch_lightning as PL
from pytorch_lightning import Trainer, seed_everything
from scripts.MyLightning import MyLightningModel
from torch.utils.data import DataLoader
import hydra
from omegaconf import DictConfig, OmegaConf
from data.dataloader import CamVidDataModule
from pytorch_lightning.callbacks import ModelCheckpoint, LearningRateMonitor
from callbacks.visualization import SegVizCallback
from pytorch_lightning.loggers import TensorBoardLogger


@hydra.main(version_base=None, config_path="/disk/twn/experiment_3/config", config_name="config")
def main(cfg: DictConfig):

    seed_everything(666, workers=True)
    data_module = CamVidDataModule(cfg)
    model = MyLightningModel(cfg=cfg, class_weights=data_module.class_weights)
    logger = TensorBoardLogger(
        save_dir=cfg.config.hydra_path,  
        name="",                     
        version=""
    )

    checkpoint_cb = ModelCheckpoint(
        monitor="val_loss",
        mode="min",
        save_top_k=1,
        filename="best-{epoch:02d}-{val_loss:.4f}"
    )

    lr_monitor = LearningRateMonitor(logging_interval='epoch')


    viz_cb = SegVizCallback(
        save_dir="vis_results",
        num_samples=3
    )

    trainer = PL.Trainer(deterministic=False, 
                        max_epochs=cfg.trainer.max_epochs,
                        devices=cfg.trainer.devices,
                        precision=cfg.trainer.precision,
                        accelerator="gpu",
                        callbacks=[checkpoint_cb, viz_cb, lr_monitor],    
                        log_every_n_steps=cfg.trainer.log_every_n_steps,
                        check_val_every_n_epoch=cfg.trainer.check_val_every_n_epoch,
                        logger=logger)
    trainer.fit(model, datamodule=data_module)


if __name__ =="__main__":
    main()