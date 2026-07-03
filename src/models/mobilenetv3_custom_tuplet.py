import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class MobileNetV3PlusExactEmbedding(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        base = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.features = base.features
        self.reduce_160 = nn.Sequential(
            nn.Conv2d(576, 160, kernel_size=1, bias=False),
            nn.BatchNorm2d(160),
            nn.SiLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1,1))
        self.to10 = nn.Conv2d(160, embedding_dim, kernel_size=1, bias=True)
        self.flat = nn.Flatten()

    def forward(self, x):
        x = self.features(x)      # N x 576 x 7 x 7
        x = self.reduce_160(x)    # N x 160 x 7 x 7
        x = self.pool(x)          # N x 160 x 1 x 1
        x = self.to10(x)          # N x 10  x 1 x 1
        x = self.flat(x)          # N x 10
        return x

class SiameseNet(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        self.embedding_net = MobileNetV3PlusExactEmbedding(embedding_dim, pretrained)

    # We just change this to accept a single image to match the tuplet loop
    def forward(self, x):
        z = self.embedding_net(x)
        z_normalized = F.normalize(z, p=2, dim=1)
        return z_normalized

def pairwise_l2(z1, z2):
    return torch.norm(z1 - z2, p=2, dim=1)
