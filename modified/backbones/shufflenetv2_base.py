import torch.nn as nn
from torchvision.models import shufflenet_v2_x1_0, ShuffleNet_V2_X1_0_Weights
from torchvision.models.feature_extraction import create_feature_extractor


class ShuffleNetV2_Base(nn.Module):
    """
    ShuffleNetV2 backbone via torchvision.
    Returns:
      f2: /4  (56x56)  -> aligned to 128 ch
      f3: /8  (28x28)  -> aligned to 256 ch
      f4: /16 (14x14)  -> aligned to 512 ch
    """
    def __init__(self, pretrained=True):
        super().__init__()
        weights = ShuffleNet_V2_X1_0_Weights.DEFAULT if pretrained else None
        backbone = shufflenet_v2_x1_0(weights=weights).eval()

        return_nodes = {
            "maxpool": "f2",  # 24 ch, 56x56
            "stage2": "f3",   # 116 ch, 28x28
            "stage3": "f4",   # 232 ch, 14x14
        }
        self.fx = create_feature_extractor(backbone, return_nodes=return_nodes)

        # align channel -> (128, 256, 512) sesuai kebutuhan CACNet
        self.align2 = nn.Conv2d(24, 128, 1)
        self.align3 = nn.Conv2d(116, 256, 1)
        self.align4 = nn.Conv2d(232, 512, 1)

    def forward(self, x):
        feats = self.fx(x)
        f2 = self.align2(feats["f2"])
        f3 = self.align3(feats["f3"])
        f4 = self.align4(feats["f4"])
        return f2, f3, f4
