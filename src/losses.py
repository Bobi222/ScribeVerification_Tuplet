import torch
from torch.nn.modules import loss

def contrastive_loss(dist, labels, margin=0.60):
    labels = labels.float()
    pos_loss = labels * torch.pow(dist, 2)
    neg_loss = (1 - labels) * torch.pow(torch.clamp(margin - dist, min=0.0), 2)
    return 0.5 * (pos_loss + neg_loss).mean()

def triplet_loss(anchor, positive, negative, margin=0.6):
    d_pos = torch.norm(anchor - positive, p=2, dim=1)
    d_neg = torch.norm(anchor - negative, p=2, dim=1)
    losses = torch.clamp(d_pos - d_neg + margin, min=0.0)
    return losses.mean()

class TotalLoss(loss._Loss):
    def __init__(self, weight, epsilon):
        super(TotalLoss, self).__init__()
        self.weight = weight
        self.eps = epsilon

    def forward(self, anc, p1, p2, p3, p4, p5, n1, n2, n3, n4, n5):
        # euc_ap: Squared Euclidean distances of anchor & positive
        euc_ap1 = torch.unsqueeze((anc - p1).pow(2).sum(1), 0)
        euc_ap2 = torch.unsqueeze((anc - p2).pow(2).sum(1), 0)
        euc_ap3 = torch.unsqueeze((anc - p3).pow(2).sum(1), 0)
        euc_ap4 = torch.unsqueeze((anc - p4).pow(2).sum(1), 0)
        euc_ap5 = torch.unsqueeze((anc - p5).pow(2).sum(1), 0)
        euc_ap = torch.cat((euc_ap1, euc_ap2, euc_ap3, euc_ap4, euc_ap5), dim=0)
        
        # Find the maximum anc_pos distance
        max_ap = torch.max(euc_ap, dim=0).values

        # euc_an: Squared Euclidean distances of anchor & negative
        euc_an1 = torch.unsqueeze((anc - n1).pow(2).sum(1), 0)
        euc_an2 = torch.unsqueeze((anc - n2).pow(2).sum(1), 0)
        euc_an3 = torch.unsqueeze((anc - n3).pow(2).sum(1), 0)
        euc_an4 = torch.unsqueeze((anc - n4).pow(2).sum(1), 0)
        euc_an5 = torch.unsqueeze((anc - n5).pow(2).sum(1), 0)
        euc_an = torch.cat((euc_an1, euc_an2, euc_an3, euc_an4, euc_an5), dim=0)
        
        # Find the minimum anc_neg distance
        min_an = torch.min(euc_an, dim=0).values

        # Dynamic device mapping so it doesn't crash
        current_device = anc.device

        min_an_exp = min_an.expand(euc_ap.size()[0], -1)
        zero_ap = torch.zeros(euc_ap.size(), device=current_device)
        disDiff1 = torch.where(euc_ap >= min_an_exp - self.eps, euc_ap - min_an_exp, zero_ap)
        
        max_ap_exp = max_ap.expand(euc_an.size()[0], -1)
        zero_an = torch.zeros(euc_an.size(), device=current_device)
        disDiff2 = torch.where(euc_an <= max_ap_exp + self.eps, max_ap_exp - euc_an, zero_an)

        exp_disDiff1 = torch.where(disDiff1 != 0, torch.exp(disDiff1), zero_ap)
        exp_disDiff2 = torch.where(disDiff2 != 0, torch.exp(disDiff2), zero_an)
        
        sum_exp1 = torch.sum(exp_disDiff1, dim=0)
        sum_exp2 = torch.sum(exp_disDiff2, dim=0)

        loss = torch.log(1 + sum_exp1 + sum_exp2).mean()

        return loss
