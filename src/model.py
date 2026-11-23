import torch
import torch.nn as nn
from torchvision import models

class DRReferralModel(nn.Module):
    def __init__(self, backbone='resnet18', pretrained=True, dropout=0.2):
        super().__init__()
        self.backbone_name = backbone
        
        if backbone == 'resnet18':
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            base = models.resnet18(weights=weights)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.encoder = base
        elif backbone == 'resnet34':
            weights = models.ResNet34_Weights.DEFAULT if pretrained else None
            base = models.resnet34(weights=weights)
            in_features = base.fc.in_features
            base.fc = nn.Identity()
            self.encoder = base
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")
            
        self.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, 1)
        )

    def forward(self, x):
        features = self.encoder(x)
        logits = self.classifier(features).squeeze(-1)
        return logits
