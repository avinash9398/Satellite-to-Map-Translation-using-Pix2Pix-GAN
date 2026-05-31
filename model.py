import torch
import torch.nn as nn

class UNetDown(nn.Module):
    """
    Downsampling block for U-Net encoder.
    Applies Conv2d -> BatchNorm2d (optional) -> LeakyReLU.
    """
    def __init__(self, in_size, out_size, normalize=True, dropout=0.0):
        super(UNetDown, self).__init__()
        layers = [nn.Conv2d(in_size, out_size, kernel_size=4, stride=2, padding=1, bias=not normalize)]
        if normalize:
            layers.append(nn.BatchNorm2d(out_size))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)


class UNetUp(nn.Module):
    """
    Upsampling block for U-Net decoder.
    Applies ConvTranspose2d -> BatchNorm2d -> Dropout (optional) -> ReLU.
    """
    def __init__(self, in_size, out_size, dropout=0.0):
        super(UNetUp, self).__init__()
        layers = [
            nn.ConvTranspose2d(in_size, out_size, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_size),
            nn.ReLU(inplace=True)
        ]
        if dropout:
            layers.append(nn.Dropout(dropout))
        self.model = nn.Sequential(*layers)

    def forward(self, x, skip_input):
        x = self.model(x)
        x = torch.cat((x, skip_input), 1) # Skip connection: concatenate channels
        return x


class UNetGenerator(nn.Module):
    """
    U-Net Generator (Pix2Pix).
    Input shape: (batch_size, 3, 256, 256)
    Output shape: (batch_size, 3, 256, 256)
    """
    def __init__(self, in_channels=3, out_channels=3):
        super(UNetGenerator, self).__init__()

        # Encoder blocks
        self.down1 = UNetDown(in_channels, 64, normalize=False)  # 256 -> 128
        self.down2 = UNetDown(64, 128)                           # 128 -> 64
        self.down3 = UNetDown(128, 256)                          # 64 -> 32
        self.down4 = UNetDown(256, 512)                          # 32 -> 16
        self.down5 = UNetDown(512, 512)                          # 16 -> 8
        self.down6 = UNetDown(512, 512)                          # 8 -> 4
        self.down7 = UNetDown(512, 512)                          # 4 -> 2
        self.down8 = UNetDown(512, 512, normalize=False)         # 2 -> 1 (Bottleneck, no batchnorm)

        # Decoder blocks (note: skip connections double the input channels for subsequent layers)
        self.up1 = UNetUp(512, 512, dropout=0.5)                 # 1 -> 2
        self.up2 = UNetUp(1024, 512, dropout=0.5)                # 2 -> 4
        self.up3 = UNetUp(1024, 512, dropout=0.5)                # 4 -> 8
        self.up4 = UNetUp(1024, 512)                             # 8 -> 16
        self.up5 = UNetUp(1024, 256)                             # 16 -> 32
        self.up6 = UNetUp(512, 128)                              # 32 -> 64
        self.up7 = UNetUp(256, 64)                               # 64 -> 128

        # Final output layer mapping to 3 channels with Tanh activation
        self.final = nn.Sequential(
            nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1), # 128 -> 256
            nn.Tanh()
        )

    def forward(self, x):
        # Encoder passes
        d1 = self.down1(x)
        d2 = self.down2(d1)
        d3 = self.down3(d2)
        d4 = self.down4(d3)
        d5 = self.down5(d4)
        d6 = self.down6(d5)
        d7 = self.down7(d6)
        d8 = self.down8(d7)

        # Decoder passes with skip connections
        u1 = self.up1(d8, d7)
        u2 = self.up2(u1, d6)
        u3 = self.up3(u2, d5)
        u4 = self.up4(u3, d4)
        u5 = self.up5(u4, d3)
        u6 = self.up6(u5, d2)
        u7 = self.up7(u6, d1)

        return self.final(u7)


class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN Discriminator (Pix2Pix).
    Evaluates overlaps of 70x70 patches to see if they are real or fake.
    Input: Concatenation of input image and target image (6 channels total).
    Output: 1-channel prediction map (e.g. 30x30 grid).
    """
    def __init__(self, in_channels=3, target_channels=3):
        super(PatchGANDiscriminator, self).__init__()

        def discriminator_block(in_filters, out_filters, normalization=True):
            """Returns layers of each discriminator block"""
            layers = [nn.Conv2d(in_filters, out_filters, kernel_size=4, stride=2, padding=1)]
            if normalization:
                layers.append(nn.BatchNorm2d(out_filters))
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            return layers

        # Input shape: (batch, 6, 256, 256)
        self.model = nn.Sequential(
            *discriminator_block(in_channels + target_channels, 64, normalization=False), # 256 -> 128
            *discriminator_block(64, 128),                                                 # 128 -> 64
            *discriminator_block(128, 256),                                                # 64 -> 32
            # Stride=1 block to preserve resolution before final classification
            nn.Conv2d(256, 512, kernel_size=4, stride=1, padding=1),                       # 32 -> 31
            nn.BatchNorm2d(512),
            nn.LeakyReLU(0.2, inplace=True),
            # Final output classification layer (1 channel)
            nn.Conv2d(512, 1, kernel_size=4, stride=1, padding=1)                          # 31 -> 30
        )

    def forward(self, img_A, img_B):
        # Concatenate images along channels: (batch_size, 6, 256, 256)
        img_input = torch.cat((img_A, img_B), 1)
        return self.model(img_input)


# Quick verification execution
if __name__ == "__main__":
    x = torch.randn(1, 3, 256, 256)
    y = torch.randn(1, 3, 256, 256)
    
    gen = UNetGenerator()
    disc = PatchGANDiscriminator()
    
    fake_y = gen(x)
    pred_fake = disc(x, fake_y)
    
    print("Generator Input shape: ", x.shape)
    print("Generator Output shape:", fake_y.shape)
    print("Discriminator Prediction shape:", pred_fake.shape)
