import torch
import torch.nn as nn
import torchvision


def encoder(pretrained):
    weights = torchvision.models.ResNet18_Weights.DEFAULT if pretrained else None
    net = torchvision.models.resnet18(weights=weights)
    net.fc = nn.Identity()
    return net


class Policy(nn.Module):
    """history=1, chunk=1: ResNet baseline. Otherwise a temporal transformer with action chunking."""

    def __init__(self, history=1, chunk=1, pretrained=True, dim=256):
        super().__init__()
        self.history, self.chunk = history, chunk
        self.enc = encoder(pretrained)
        if history == 1 and chunk == 1:
            self.head = nn.Sequential(nn.Linear(512, dim), nn.ReLU(), nn.Dropout(0.1), nn.Linear(dim, 7))
        else:
            self.proj = nn.Linear(512, dim)
            self.pos = nn.Parameter(torch.randn(1, history, dim) * 0.02)
            self.query = nn.Parameter(torch.randn(1, chunk, dim) * 0.02)
            self.tf = nn.Transformer(dim, 4, 2, 2, dim * 4, 0.1, batch_first=True)
            self.head = nn.Linear(dim, 7)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def features(self, x):                      # x: [B,history,H,W]
        b, h, H, W = x.shape
        img = x.reshape(b * h, 1, H, W).expand(-1, 3, -1, -1)
        return self.enc((img - self.mean) / self.std).reshape(b, h, -1)

    def forward(self, x, return_features=False):
        f = self.features(x)
        if self.history == 1 and self.chunk == 1:
            out = self.head(f[:, 0]).unsqueeze(1)
        else:
            out = self.head(self.tf(self.proj(f) + self.pos, self.query.expand(len(x), -1, -1)))
        return (out, f[:, -1]) if return_features else out
