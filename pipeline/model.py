"""1D-CNN for single-beat classification with built-in Class Activation Maps.

Architecture: 4 conv blocks -> global average pooling, concatenated with
an MLP embedding of standardised RR-interval features -> one linear layer.
Because the head is a single linear layer over the pooled conv features,
CAM_k(t) = sum_c W[k, c] * A_c(t) is exact for the waveform branch, and we
export it as a second ONNX output so the browser can draw explanations.
"""
from __future__ import annotations

import torch
from torch import nn

N_RR = 5  # RR features per beat (see data.rr_features)


def block(cin: int, cout: int, k: int, pool: bool) -> nn.Sequential:
    layers = [nn.Conv1d(cin, cout, k, padding=k // 2), nn.BatchNorm1d(cout), nn.ReLU(inplace=True)]
    if pool:
        layers.append(nn.MaxPool1d(2))
    return nn.Sequential(*layers)


class BeatCNN(nn.Module):
    def __init__(self, n_classes: int = 4, rr_mean=None, rr_std=None):
        super().__init__()
        self.features = nn.Sequential(
            block(1, 32, 7, True),    # 256 -> 128
            block(32, 64, 5, True),   # 128 -> 64
            block(64, 64, 5, True),   # 64 -> 32
            block(64, 128, 3, False),  # 32
        )
        self.dropout = nn.Dropout(0.5)
        self.rr_mlp = nn.Sequential(nn.Linear(N_RR, 32), nn.ReLU(inplace=True), nn.Linear(32, 16), nn.ReLU(inplace=True))
        self.head = nn.Linear(128 + 16, n_classes)
        self.register_buffer("rr_mean", torch.as_tensor(rr_mean if rr_mean is not None else [0.0] * N_RR, dtype=torch.float32))
        self.register_buffer("rr_std", torch.as_tensor(rr_std if rr_std is not None else [1.0] * N_RR, dtype=torch.float32))

    def forward(self, beat: torch.Tensor, rr: torch.Tensor):
        a = self.features(beat)                     # [N, 128, 32]
        pooled = a.mean(-1)                         # [N, 128]
        rrn = (rr - self.rr_mean) / self.rr_std     # [N, 5]
        logits = self.head(self.dropout(torch.cat([pooled, self.rr_mlp(rrn)], 1)))
        w = self.head.weight[:, :128]               # [K, 128]
        cam = torch.einsum("kc,nct->nkt", w, a)     # [N, K, 32]
        return logits, cam
