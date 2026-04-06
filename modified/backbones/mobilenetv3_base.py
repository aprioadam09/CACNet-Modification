import torch
import torch.nn as nn
import timm

class MobileNetV3Small_Base(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            "mobilenetv3_small_100",
            pretrained=pretrained,
            features_only=True,
            out_indices=(1, 2, 3)  # /4, /8, /16
        )

        ch = self.backbone.feature_info.channels()  # harusnya [16, 24, 48]
        self.align2 = nn.Conv2d(ch[0], 128, 1) if ch[0] != 128 else nn.Identity()
        self.align3 = nn.Conv2d(ch[1], 256, 1) if ch[1] != 256 else nn.Identity()
        self.align4 = nn.Conv2d(ch[2], 512, 1) if ch[2] != 512 else nn.Identity()

    def forward(self, x):
        f2, f3, f4 = self.backbone(x)
        f2 = self.align2(f2)
        f3 = self.align3(f3)
        f4 = self.align4(f4)
        return f2, f3, f4

