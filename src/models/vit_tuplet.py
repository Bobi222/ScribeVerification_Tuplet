import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
import torch.nn.functional as F

class ViT_Embedding(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = vit_b_16(weights=weights)

        in_features = self.vit.heads.head.in_features
        self.vit.heads.head = nn.Linear(in_features, embedding_dim)

    def forward(self, x):
        return self.vit(x)

class SiameseNet(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        self.embedding_net = ViT_Embedding(embedding_dim, pretrained)

    def forward(self, x):
        #return self.embedding_net(x)
        z = self.embedding_net(x)
        z_normalized = F.normalize(z, p=2, dim=1)
        return z_normalized

def pairwise_l2(z1, z2):
    return torch.norm(z1 - z2, p=2, dim=1)
