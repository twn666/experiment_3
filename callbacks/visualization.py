import os
import torch
from pytorch_lightning.callbacks import Callback
from torchvision.utils import save_image
from datetime import datetime
from utils.camvid_palette import label_to_color


class SegVizCallback(Callback):
    def __init__(self, save_dir="vis_results", num_samples=3,
                 mean=[0.485, 0.456, 0.406],
                 std=[0.229, 0.224, 0.225]):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M")
        self.save_dir = os.path.join(save_dir, timestamp)
        self.num_samples = num_samples
        self.mean = mean
        self.std = std
        os.makedirs(save_dir, exist_ok=True)

    def denormalize(self, img):
        mean = torch.tensor(self.mean, device=img.device).view(3,1,1)
        std = torch.tensor(self.std, device=img.device).view(3,1,1)
        img = img * std + mean
        return img.clamp(0,1)

    def on_validation_epoch_end(self, trainer, pl_module):
        dataloader = trainer.datamodule.val_dataloader()
        imgs, gts = next(iter(dataloader))
        imgs = imgs.to(pl_module.device)

        with torch.no_grad():
            preds = torch.argmax(pl_module(imgs), dim=1)

        epoch = trainer.current_epoch
        out_dir = os.path.join(self.save_dir, f"epoch_{epoch}")
        os.makedirs(out_dir, exist_ok=True)

        for i in range(min(self.num_samples, imgs.size(0))):
            #img_vis = self.denormalize(imgs[i].detach().cpu())
            save_image(imgs[i], f"{out_dir}/img_{i}.png")

            label_to_color(gts[i].numpy()).save(f"{out_dir}/gt_{i}.png")
            label_to_color(preds[i].cpu().numpy()).save(f"{out_dir}/pred_{i}.png")

