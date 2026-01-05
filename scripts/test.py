
import pytorch_lightning as PL
from pytorch_lightning import Trainer, seed_everything
from scripts.MyLightning import MyLightningModel
from torch.utils.data import DataLoader
from data.dataloader import CamVidDataModule
import hydra
from omegaconf import DictConfig, OmegaConf

@hydra.main(version_base=None, config_path="/disk/twn/experiment_3/config", config_name="config")
def main(cfg: DictConfig):

    seed_everything(666, workers=True)

    data_module = CamVidDataModule(cfg)

    model = MyLightningModel.load_from_checkpoint(checkpoint_path=cfg.testing.checkpoint_path, cfg=cfg)


    trainer = Trainer(accelerator="gpu", devices=cfg.trainer.devices)
    trainer.test(model=model, datamodule=data_module)

if __name__ =="__main__":
    main()