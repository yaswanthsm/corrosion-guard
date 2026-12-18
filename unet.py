"""U-Net rebuilt from the key/shape layout of unet_corrosion.pt (32-64-128-256-512, 1-channel mask)."""
import torch, torch.nn as nn, torch.nn.functional as F

def block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True),
                         nn.Conv2d(o, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(True))

class UNet(nn.Module):
    def __init__(self, cat="x_skip"):
        super().__init__()
        ch = [32, 64, 128, 256, 512]; self.cat = cat
        self.down = nn.ModuleList([block(i, o) for i, o in zip([3] + ch[:-1], ch)])
        self.up = nn.ModuleList([nn.ConvTranspose2d(ch[i], ch[i - 1], 2, 2) for i in range(4, 0, -1)])
        self.dec = nn.ModuleList([block(ch[i], ch[i - 1]) for i in range(4, 0, -1)])
        self.out = nn.Conv2d(32, 1, 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.down):
            x = d(x)
            if i < 4:
                skips.append(x); x = F.max_pool2d(x, 2)
        for u, d, k in zip(self.up, self.dec, skips[::-1]):
            x = u(x)
            x = d(torch.cat([x, k] if self.cat == "x_skip" else [k, x], 1))
        return self.out(x)
