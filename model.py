import torch
from torch import nn


def get_device():
    """Prefer CUDA, then Apple MPS, then CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BasicConv2d(nn.Module):
    """Apply a bias-free convolution, batch normalization and ReLU."""

    def __init__(self, in_channels, out_channels, **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class Inception(nn.Module):
    def __init__(self, in_channels, c1, c2, c3, c4):
        super(Inception, self).__init__()

        # Project the input directly with a 1x1 convolution.
        self.p1_1 = BasicConv2d(in_channels, c1, kernel_size=1)

        # Reduce channels before the 3x3 convolution.
        self.p2_1 = BasicConv2d(in_channels, c2[0], kernel_size=1)
        self.p2_2 = BasicConv2d(c2[0], c2[1], kernel_size=3, padding=1)

        # Reduce channels before the more expensive 5x5 convolution.
        self.p3_1 = BasicConv2d(in_channels, c3[0], kernel_size=1)
        self.p3_2 = BasicConv2d(c3[0], c3[1], kernel_size=5, padding=2)

        # Pool without downsampling, then project the channels.
        self.p4_1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.p4_2 = BasicConv2d(in_channels, c4, kernel_size=1)

    def forward(self, x):
        p1 = self.p1_1(x)

        p2 = self.p2_2(self.p2_1(x))

        p3 = self.p3_2(self.p3_1(x))

        p4 = self.p4_2(self.p4_1(x))

        # Concatenate the four branches along the channel axis (NCHW).
        return torch.cat((p1, p2, p3, p4), dim=1)

class GoogLeNet(nn.Module):
    def __init__(self, Inception, num_classes=5):
        super(GoogLeNet, self).__init__()

        # The stem reduces 224x224 RGB inputs to 64x56x56.
        self.b1 = nn.Sequential(
            BasicConv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        self.b2 = nn.Sequential(
            # Use a bottleneck to reduce the cost of the next convolution.
            BasicConv2d(64, 32, kernel_size=1),

            BasicConv2d(32, 192, kernel_size=3, padding=1),

            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Two Inception blocks produce 480 channels at 28x28.
        self.b3 = nn.Sequential(
            Inception(192, 64, (96, 128), (16, 32), 32),
            Inception(256, 128, (128, 192), (32, 96), 64),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Five Inception blocks expand the feature maps to 832 channels.
        self.b4 = nn.Sequential(
            Inception(480, 192, (96, 208), (16, 48), 64),
            Inception(512, 160, (112, 224), (24, 64), 64),
            Inception(512, 128, (128, 256), (24, 64), 64),
            Inception(512, 112, (128, 288), (32, 64), 64),
            Inception(528, 256, (160, 320), (32, 128), 128),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.b5 = nn.Sequential(
            Inception(832, 256, (160, 320), (32, 128), 128),

            Inception(832, 384, (192, 384), (48, 128), 128),

            # Global average pooling produces one value per channel.
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),  # [N, 1024]
            nn.Dropout(p=0.4),
            nn.Linear(1024, num_classes),
        )

        # Initialize all layers, including those inside the Inception branches.
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.b1(x)
        x = self.b2(x)
        x = self.b3(x)
        x = self.b4(x)
        x = self.b5(x)
        return x

if __name__ == '__main__':
    from torchsummary import summary

    print("Training device:", get_device())
    # torchsummary accepts only CUDA or CPU.
    summary_device = "cuda" if torch.cuda.is_available() else "cpu"
    net = GoogLeNet(Inception, num_classes=15).to(summary_device)
    summary(net, input_size=(3, 224, 224), device=summary_device)
