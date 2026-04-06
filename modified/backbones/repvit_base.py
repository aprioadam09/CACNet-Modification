import torch.nn as nn
import timm

class RepViT_Base(nn.Module):
    """
    RepViT m0.9 (timm) for CACNet.
    Use out_indices=(0,1,2) -> reductions /4,/8,/16 with channels 48,96,192.
    Align to 128/256/512.
    """
    def __init__(self, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            "repvit_m0_9",
            pretrained=pretrained,
            features_only=True,
            out_indices=(0, 1, 2)
        )

        ch = self.backbone.feature_info.channels()  # [48, 96, 192]
        self.align2 = nn.Conv2d(ch[0], 128, 1) if ch[0] != 128 else nn.Identity()
        self.align3 = nn.Conv2d(ch[1], 256, 1) if ch[1] != 256 else nn.Identity()
        self.align4 = nn.Conv2d(ch[2], 512, 1) if ch[2] != 512 else nn.Identity()

    def forward(self, x):
        f2, f3, f4 = self.backbone(x)
        return self.align2(f2), self.align3(f3), self.align4(f4)
