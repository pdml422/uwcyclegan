import torch
import torch.nn as nn
from torchvision import models


###########################################################
# Dense Block as described in Figure 4b of the paper
###########################################################
class DenseLayer(nn.Module):
    """
    A single layer within the DenseBlock, corresponding to one L block (e.g., L1, L2...).
    It consists of a 1x1 conv (bottleneck) followed by a 3x3 conv.
    """

    def __init__(self, in_channels, growth_rate):
        super(DenseLayer, self).__init__()
        # According to Figure 4b, the structure is Conv-X-64 -> Conv-64-16
        # Let's assume the first conv is a bottleneck
        bottleneck_channels = 64
        self.block = nn.Sequential(
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, bottleneck_channels, kernel_size=1, stride=1, padding=0),
            nn.InstanceNorm2d(bottleneck_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(bottleneck_channels, growth_rate, kernel_size=3, stride=1, padding=1)
        )

    def forward(self, x):
        return self.block(x)


class DenseBlock(nn.Module):
    """
    The DenseNet block as shown in Figure 4b. It contains multiple DenseLayers.
    """

    def __init__(self, in_channels, num_layers=8, growth_rate=16):
        super(DenseBlock, self).__init__()
        self.layers = nn.ModuleList()

        # Bottleneck layer 'T' in Figure 4b, Conv-256-128
        # Assuming in_channels is 256
        bottleneck_T_channels = 128
        self.bottleneck_T = nn.Sequential(
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels, bottleneck_T_channels, kernel_size=1, stride=1, padding=0)
        )

        current_channels = bottleneck_T_channels
        for i in range(num_layers):
            self.layers.append(DenseLayer(current_channels, growth_rate))
            current_channels += growth_rate

    def forward(self, x):
        bottleneck_out = self.bottleneck_T(x)

        features = [bottleneck_out]
        for layer in self.layers:
            layer_input = torch.cat(features, 1)
            layer_output = layer(layer_input)
            features.append(layer_output)

        return torch.cat(features, 1)


##############################################
# Generator for UW-CycleGAN
##############################################
class GeneratorUW(nn.Module):
    """
    Generator architecture for UW-CycleGAN based on Figure 2 and Figure 4a.
    Architecture: c7s1-64, d128, d256, 3xDenseBlocks, u128, u64, c7s1-3
    """

    def __init__(self, input_shape, num_dense_blocks=3):
        super(GeneratorUW, self).__init__()
        channels = input_shape[0]

        # 1. Initial convolution block (Encoder part 1)
        model = [
            nn.ReflectionPad2d(channels),
            nn.Conv2d(channels, 64, kernel_size=7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True),
        ]
        in_channels = 64

        # 2. Downsampling (Encoder part 2)
        for _ in range(2):
            out_channels = in_channels * 2
            model += [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                nn.InstanceNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
            in_channels = out_channels

        # 3. DenseNet Blocks (Transformation)
        for _ in range(num_dense_blocks):
            # Input to DenseBlock is 256, output is also 256 (128 from T + 8*16 from Ls)
            model += [DenseBlock(in_channels=256)]

        # 4. Upsampling (Decoder)
        for _ in range(2):
            out_channels = in_channels // 2
            model += [
                nn.ConvTranspose2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
            in_channels = out_channels

        # 5. Output layer
        model += [
            nn.ReflectionPad2d(channels),
            nn.Conv2d(in_channels, channels, kernel_size=7),
            nn.Tanh(),
        ]

        self.model = nn.Sequential(*model)

    def forward(self, x):
        return self.model(x)


##############################
#        Discriminator
##############################
class Discriminator(nn.Module):
    """
    The paper mentions the discriminator comprises five full convolution layers (PatchGAN).
    C64-C128-C256-C512-C1
    """

    def __init__(self, input_shape):
        super(Discriminator, self).__init__()
        channels, _, _ = input_shape

        def discriminator_block(in_filters, out_filters, normalize=True):
            layers = [nn.Conv2d(in_filters, out_filters, kernel_size=4, stride=2, padding=1)]
            if normalize:
                layers.append(nn.InstanceNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        self.model = nn.Sequential(
            *discriminator_block(channels, 64, normalize=False),
            *discriminator_block(64, 128),
            *discriminator_block(128, 256),
            *discriminator_block(256, 512),
            nn.ZeroPad2d((1, 0, 1, 0)),
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)
        )

    def forward(self, img):
        return self.model(img)


###########################################################
# VGG19 for Content Loss Calculation
###########################################################
class VGG19(nn.Module):
    def __init__(self, requires_grad=False):
        super(VGG19, self).__init__()
        vgg_pretrained_features = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        self.slice = nn.Sequential()
        # Use conv4_4 layer features, which is the 21st layer
        for x in range(22):
            self.slice.add_module(str(x), vgg_pretrained_features[x])

        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False

    def forward(self, X):
        h = self.slice(X)
        return h