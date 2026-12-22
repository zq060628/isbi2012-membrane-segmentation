"""MindSpore U-Net and losses for binary EM membrane segmentation."""

from mindspore import nn, ops


def double_conv(in_channels: int, out_channels: int) -> nn.SequentialCell:
    return nn.SequentialCell(
        nn.Conv2d(in_channels, out_channels, 3, pad_mode="same"),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.Conv2d(out_channels, out_channels, 3, pad_mode="same"),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
    )


class UpBlock(nn.Cell):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.up = nn.Conv2dTranspose(
            in_channels, out_channels, kernel_size=2, stride=2, pad_mode="valid"
        )
        self.conv = double_conv(2 * out_channels, out_channels)

    def construct(self, lower, skip):
        return self.conv(ops.concat((skip, self.up(lower)), axis=1))


class UNet(nn.Cell):
    """Four downsampling stages with one logit per input pixel."""

    def __init__(self):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder1 = double_conv(1, 16)
        self.encoder2 = double_conv(16, 32)
        self.encoder3 = double_conv(32, 64)
        self.encoder4 = double_conv(64, 128)
        self.bottleneck = double_conv(128, 256)
        self.decoder4 = UpBlock(256, 128)
        self.decoder3 = UpBlock(128, 64)
        self.decoder2 = UpBlock(64, 32)
        self.decoder1 = UpBlock(32, 16)
        self.head = nn.Conv2d(16, 1, kernel_size=1, has_bias=True)

    def full_resolution_features(self, image):
        skip1 = self.encoder1(image)
        skip2 = self.encoder2(self.pool(skip1))
        skip3 = self.encoder3(self.pool(skip2))
        skip4 = self.encoder4(self.pool(skip3))
        features = self.bottleneck(self.pool(skip4))
        features = self.decoder4(features, skip4)
        features = self.decoder3(features, skip3)
        features = self.decoder2(features, skip2)
        features = self.decoder1(features, skip1)
        return skip1, features

    def construct(self, image):
        _, features = self.full_resolution_features(image)
        return self.head(features)


class MembraneLoss(nn.Cell):
    def __init__(self, add_dice: bool):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.add_dice = add_dice

    def construct(self, logits, labels):
        bce = self.bce(logits, labels)
        if self.add_dice:
            probabilities = ops.sigmoid(logits)
            intersection = ops.sum(probabilities * labels, (1, 2, 3))
            size = ops.sum(probabilities + labels, (1, 2, 3))
            dice = (2.0 * intersection + 1e-6) / (size + 1e-6)
            return bce + 1.0 - ops.mean(dice)
        return bce
