import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F

class VGG19Embedding(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.vgg19(weights=weights)

        in_ch = net.classifier[-1].in_features
        net.classifier[-1] = nn.Linear(in_ch, embedding_dim)

        self.model = net

    def forward(self, x):
        return self.model(x)

class SiameseNet(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        self.embedding_net = VGG19Embedding(embedding_dim, pretrained)

    def forward(self, x):
        #return self.embedding_net(x)
        z = self.embedding_net(x)
        z_normalized = F.normalize(z, p=2, dim=1)
        return z_normalized

def pairwise_l2(z1, z2):
    return torch.norm(z1 - z2, p=2, dim=1)
