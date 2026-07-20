"""
CornerNet model for corner point detection.
Mirrors cnn-memo/model.py for self-contained ML backend deployment.
Uses MobileNetV2 as backbone, outputs 8-dimensional vector (4 corner points).
"""

import torch
import torch.nn as nn
from torchvision import models


class CornerNet(nn.Module):
    """
    Corner point detection model based on MobileNetV2.
    Output: 8-dim vector [x1,y1, x2,y2, x3,y3, x4,y4] in [0, 1] range.
    """

    def __init__(self, num_outputs=8, pretrained=True):
        super(CornerNet, self).__init__()
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        mobilenet = models.mobilenet_v2(weights=weights)
        self.backbone = mobilenet.features
        self.num_features = 1280
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(self.num_features, num_outputs)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        features = self.backbone(x)
        features = self.avgpool(features)
        features = features.view(features.size(0), -1)
        output = torch.sigmoid(self.fc(features))
        return output
