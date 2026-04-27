from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torchvision.models as models
from efficientnet_pytorch import EfficientNet


def conv_block(in_channels: int, out_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(),
        nn.MaxPool2d(2),
    )


class ConvNet(nn.Module):
    def __init__(self, x_dim: int = 3, hid_dim: int = 64, z_dim: int = 64):
        super().__init__()
        self.encoder = nn.Sequential(
            conv_block(x_dim, hid_dim),
            conv_block(hid_dim, hid_dim),
            conv_block(hid_dim, hid_dim),
            conv_block(hid_dim, z_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return x.view(x.size(0), -1)


class Efnet(nn.Module):
    def __init__(self, ver: str = "b3", pretrained: bool = True):
        super().__init__()
        if pretrained:
            self.encoder = EfficientNet.from_pretrained(f"efficientnet-{ver}", include_top=False)
        else:
            self.encoder = EfficientNet.from_name(f"efficientnet-{ver}", include_top=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return x.view(x.size(0), -1)


class Mbnet(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.encoder = models.mobilenet_v3_large(pretrained=pretrained)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        return x.view(x.size(0), -1)


class SubspaceProjection(nn.Module):
    def __init__(self, num_dim: int = 2):
        super().__init__()
        self.num_dim = num_dim

    def create_subspace(self, supportset_features: torch.Tensor, class_size: int, sample_size: int):
        all_hyper_planes = []
        means = []
        for ii in range(class_size):
            all_support = supportset_features[ii]
            mean_i = torch.mean(all_support, dim=0)
            means.append(mean_i)
            centered = all_support - mean_i.unsqueeze(0).repeat(sample_size, 1)
            centered_t = torch.transpose(centered, 0, 1)
            uu, _s, _v = torch.svd(centered_t.double(), some=False)
            all_hyper_planes.append(uu.float()[:, : self.num_dim])

        all_hyper_planes_t = torch.stack(all_hyper_planes, dim=0)
        means_t = torch.stack(means)
        if len(all_hyper_planes_t.size()) < 3:
            all_hyper_planes_t = all_hyper_planes_t.unsqueeze(-1)
        return all_hyper_planes_t, means_t

    def projection_metric(self, target_features: torch.Tensor, hyperplanes: torch.Tensor, mu: torch.Tensor):
        eps = 1e-12
        batch_size = target_features.shape[0]
        class_size = hyperplanes.shape[0]

        similarities = []
        discriminative_loss = 0.0

        for j in range(class_size):
            h_plane_j = hyperplanes[j].unsqueeze(0).repeat(batch_size, 1, 1)
            target_expanded = (target_features - mu[j].expand_as(target_features)).unsqueeze(-1)
            projected = torch.bmm(h_plane_j, torch.bmm(torch.transpose(h_plane_j, 1, 2), target_expanded))
            projected = torch.squeeze(projected) + mu[j].unsqueeze(0).repeat(batch_size, 1)
            diff = target_features - projected

            query_loss = -torch.sqrt(torch.sum(diff * diff, dim=-1) + eps)
            similarities.append(query_loss)

            for k in range(class_size):
                if j != k:
                    temp_loss = torch.mm(torch.transpose(hyperplanes[j], 0, 1), hyperplanes[k])
                    discriminative_loss = discriminative_loss + torch.sum(temp_loss * temp_loss)

        return torch.stack(similarities, dim=1), discriminative_loss


def create_model(modelname: str, device: torch.device) -> nn.Module:
    key = modelname.replace("aug", "")
    model = {
        "cnn": ConvNet,
        "mbnet": lambda: Mbnet(pretrained=True),
        "mbnet_no": lambda: Mbnet(pretrained=False),
        "efnetb0": lambda: Efnet(ver="b0", pretrained=True),
        "efnetb1": lambda: Efnet(ver="b1", pretrained=True),
        "efnetb2": lambda: Efnet(ver="b2", pretrained=True),
        "efnetb3": lambda: Efnet(ver="b3", pretrained=True),
        "efnetb4": lambda: Efnet(ver="b4", pretrained=True),
        "efnetb5": lambda: Efnet(ver="b5", pretrained=True),
    }.get(key)

    if model is None:
        raise ValueError(f"Unsupported modelname: {modelname}")

    instance = model() if callable(model) else model
    return instance.to(device)


def create_optimizers(model: nn.Module, args: dict):
    optimizer = torch.optim.Adam(model.parameters(), lr=args["lr"])
    step_size = 5 if args["shot"] > 1 else 10
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.5)
    return optimizer, scheduler
