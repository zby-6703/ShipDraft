"""VDDNet 的 ResNet-50 骨干和模型配置。

通过 python archive/Comparison_Experiment_02/predict.py 加载原权重。
原实现取自 ShipDraft-Paper 68d7f6f。
"""
from torch import nn
from torchvision.models import resnet50

from .._literature.model import LiteratureModel


class ResidualBackbone(nn.Module):
    channels = (64, 256, 512, 1024, 2048)

    def __init__(self):
        super().__init__()
        self.net = resnet50()
        self.net.fc = nn.Identity()

    def forward(self, x):
        p1 = self.net.relu(self.net.bn1(self.net.conv1(x)))
        p2 = self.net.layer1(self.net.maxpool(p1))
        p3 = self.net.layer2(p2)
        p4 = self.net.layer3(p3)
        return p1, p2, p3, p4, self.net.layer4(p4)


class VDDNet(LiteratureModel):
    def __init__(self):
        super().__init__("wang", ResidualBackbone())
