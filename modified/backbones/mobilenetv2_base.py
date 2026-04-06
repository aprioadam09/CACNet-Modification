import torch
import torch.nn as nn
import timm

class MobileNetV2_Base(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            'mobilenetv2_100',
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3)
        )
        
        # Channel alignment (if needed)
        self.align2 = nn.Conv2d(24, 128, 1) if 24 != 128 else nn.Identity()
        self.align3 = nn.Conv2d(32, 256, 1) if 32 != 256 else nn.Identity()
        self.align4 = nn.Conv2d(96, 512, 1) if 96 != 512 else nn.Identity()

    def forward(self, x):
        features = self.backbone(x)
        f2, f3, f4 = features[0], features[1], features[2]
        f2 = self.align2(f2)
        f3 = self.align3(f3)
        f4 = self.align4(f4)
        return f2, f3, f4
