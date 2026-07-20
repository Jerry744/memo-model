"""
CornerNet model for corner point detection.
Mirrors cnn-memo/model.py for self-contained ML backend deployment.
Uses MobileNetV2 as backbone, outputs 8-dimensional vector (4 corner points)
plus an orientation classification head.
"""

import torch
import torch.nn as nn
from torchvision import models


class CornerNet(nn.Module):
    """
    Corner point detection model based on MobileNetV2.

    Outputs:
        - corners: 8-dim vector [x1,y1, x2,y2, x3,y3, x4,y4] in [0, 1] range
        - orientation: 1-dim scalar in [0, 1] (0 = horizontal, 1 = vertical)

    When legacy_mode=True, forward() returns a plain tensor (corners only)
    for backward compatibility with the running docker service.
    """

    def __init__(self, num_outputs=8, num_orientations=1, pretrained=True,
                 legacy_mode=False):
        super(CornerNet, self).__init__()
        self.legacy_mode = legacy_mode

        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        mobilenet = models.mobilenet_v2(weights=weights)
        self.backbone = mobilenet.features
        self.num_features = 1280
        self.avgpool = nn.AdaptiveAvgPool2d(1)

        # Corner regression head
        self.fc = nn.Linear(self.num_features, num_outputs)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

        # Orientation classification head (small MLP)
        self.orientation_head = nn.Sequential(
            nn.Linear(self.num_features, 64),
            nn.ReLU(),
            nn.Linear(64, num_orientations),
        )
        nn.init.xavier_uniform_(self.orientation_head[0].weight)
        nn.init.zeros_(self.orientation_head[0].bias)
        nn.init.xavier_uniform_(self.orientation_head[2].weight)
        nn.init.zeros_(self.orientation_head[2].bias)

    def forward(self, x):
        features = self.backbone(x)
        features = self.avgpool(features)
        features = features.view(features.size(0), -1)

        corners = torch.sigmoid(self.fc(features))
        orientation = torch.sigmoid(self.orientation_head(features))

        if self.legacy_mode:
            return corners

        return {"corners": corners, "orientation": orientation}
