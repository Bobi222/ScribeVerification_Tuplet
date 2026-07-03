import torch
import torch.nn as nn
import torchvision.models as models

class ResNet50Embedding(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        net = models.resnet50(weights=weights)
        in_ch = net.fc.in_features
        net.fc = nn.Linear(in_ch, embedding_dim)
        self.model = net

    def forward(self, x):
        return self.model(x)

class TripletNet(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        self.embedding_net = ResNet50Embedding(embedding_dim, pretrained)

    def forward_once(self, x):
        return self.embedding_net(x)

    def forward(self, anchor, positive, negative):
        z_anchor = self.forward_once(anchor)
        z_pos = self.forward_once(positive)
        z_neg = self.forward_once(negative)
        return z_anchor, z_pos, z_neg
    
    def forward_pair(self, x1, x2):
        z1 = self.forward_once(x1)
        z2 = self.forward_once(x2)
        return z1, z2

def pairwise_l2(z1, z2):
    return torch.norm(z1 - z2, p=2, dim=1)
