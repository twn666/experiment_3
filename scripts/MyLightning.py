import pytorch_lightning as L
import torch
from model.model import SegNet
import torch.nn as nn

class MyLightningModel(L.LightningModule):
    def __init__(self, cfg, class_weights=None):
        super().__init__()
        self.cfg = cfg
        self.model_cfg = self.cfg.model.model_settings
        self.model = SegNet(in_chn=self.model_cfg.input_channels, out_chn=self.model_cfg.num_classes)
        if class_weights is not None:
            self.criterion = torch.nn.CrossEntropyLoss(
                weight=class_weights.to(self.device),
            )
        else:
            self.criterion = torch.nn.CrossEntropyLoss()
        self.lr = self.model_cfg.lr
        self.num_classes = self.model_cfg.num_classes

        self.register_buffer("confusion_matrix", torch.zeros(self.num_classes, self.num_classes, dtype=torch.long))

    def forward(self, x):

        return self.model(x)
    
    def training_step(self, batch, batch_idx):
        x, gt = batch
        gt = gt.long()
        output = self.model(x)
        loss = self.criterion(output, gt)
        self.log("train_loss", loss, on_step=True, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)
        return loss
    
    def validation_step(self, batch, batch_idx):
        x, gt = batch
        gt = gt.long()
        output = self.model(x)
        loss = self.criterion(output, gt)
        self.log("val_loss", loss, on_step=False, on_epoch=True, prog_bar=True, logger=True, sync_dist=True)

    def test_step(self, batch, batch_idx):
        x, gt = batch
        gt = gt.long()
        output = self.model(x)
        pred = torch.argmax(output, dim=1)

        gt = gt.view(-1)
        pred = pred.view(-1)
        k = gt * self.num_classes + pred
        bincount = torch.bincount(k,minlength=self.num_classes ** 2)
        self.confusion_matrix += bincount.view(self.num_classes, self.num_classes)



    def on_test_epoch_end(self):
        cm = self.confusion_matrix.float()

        pixel_acc = torch.diag(cm).sum() / cm.sum()

        intersection = torch.diag(cm)
        union = cm.sum(dim=1) + cm.sum(dim=0) - intersection
        iou = intersection / (union + 1e-6)
        miou = iou.mean()

        self.log("test_pixel_acc", pixel_acc, prog_bar=True, sync_dist=True)

        self.log("test_miou", miou, prog_bar=True, sync_dist=True)

        self.confusion_matrix.zero_()


    def configure_optimizers(self):
        optimizer = torch. optim.SGD(self.parameters(), lr=self.lr, momentum=0.5)
        sched_cfg = self.cfg.training_hyperparameters.scheduler
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=sched_cfg.step_size, gamma=sched_cfg.gamma)

        return {
              "optimizer": optimizer,
              "lr_scheduler": {
                  "scheduler": scheduler,
                  "interval": sched_cfg.interval,
                  "name": "lr"}
        }


