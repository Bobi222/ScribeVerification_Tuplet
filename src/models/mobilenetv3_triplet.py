import torch
import torch.nn as nn
import torchvision.models as models

class MobileNetV3PlusEmbedding(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        base = models.mobilenet_v3_small(
            weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
        )
        self.features = base.features   # convolution + 15 block modules
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.conv1x1_to10 = nn.Conv2d(576, embedding_dim, kernel_size=1, bias=True)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.features(x)        # -> N x 576 x 7 x 7
        x = self.pool(x)            # -> N x 576 x 1 x 1
        x = self.conv1x1_to10(x)    # -> N x 10 x 1 x 1
        x = self.flatten(x)         # -> N x 10
        return x


class TripletNet(nn.Module):
    def __init__(self, embedding_dim=10, pretrained=True):
        super().__init__()
        self.embedding_net = MobileNetV3PlusEmbedding(embedding_dim, pretrained)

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
