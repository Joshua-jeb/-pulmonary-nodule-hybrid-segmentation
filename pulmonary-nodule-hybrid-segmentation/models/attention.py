"""Attention modules extracted from train_new_note.ipynb (cell 2)."""
import torch
import torch.nn as nn


class CAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        proj_query = x.view(batch, channels, -1)
        proj_key = x.view(batch, channels, -1).permute(0, 2, 1)
        energy = torch.bmm(proj_query, proj_key)
        attention = self.softmax(energy)
        proj_value = x.view(batch, channels, -1)
        out = torch.bmm(attention, proj_value)
        out = out.view(batch, channels, height, width)
        return self.gamma * out + x


class PAM(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(1))
        self.query_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        batch, channels, height, width = x.shape
        query = self.query_conv(x).view(batch, -1, height * width).permute(0, 2, 1)
        key = self.key_conv(x).view(batch, -1, height * width)
        energy = torch.bmm(query, key)
        attention = self.softmax(energy)
        value = self.value_conv(x).view(batch, channels, height * width)
        out = torch.bmm(value, attention.permute(0, 2, 1))
        out = out.view(batch, channels, height, width)
        return self.gamma * out + x


class DualAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.cam = CAM(channels)
        self.pam = PAM(channels)

    def forward(self, x):
        x = self.cam(x)
        x = self.pam(x)
        return x
