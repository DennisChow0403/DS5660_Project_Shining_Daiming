"""Convolution-only CTC baseline (no attention, no recurrence)."""
import torch.nn.functional as F
from torch import nn

from .base import CTCModel


class ConvBlock(nn.Module):
    """Pre-norm residual block: depthwise temporal conv, then a position-wise MLP."""

    def __init__(self, dim, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Dropout(dropout),
                                 nn.Linear(2 * dim, dim), nn.Dropout(dropout))

    def forward(self, x, mask):  # x [B, T, C], mask [B, T, 1]
        y = self.norm(x) * mask
        y = self.depthwise(y.transpose(1, 2)).transpose(1, 2)
        return (x + self.mlp(y)) * mask


class ConvCTC(CTCModel):
    """Linear input projection, `depth` conv blocks, frame subsampling by
    `stride` after the first third of the blocks, and a linear CTC head."""

    def __init__(self, num_features, vocab_size, dim=192, depth=6, kernel=11, stride=2, dropout=0.1):
        super().__init__(num_features, vocab_size)
        if not isinstance(stride, int) or stride < 1 or depth < 0:
            raise ValueError("stride must be a positive integer and depth nonnegative")
        self.ctc_stride = stride if depth > 0 else 1
        self.stride = stride
        self.subsample_after = depth // 3
        self.proj = nn.Linear(num_features, dim)
        self.blocks = nn.ModuleList(ConvBlock(dim, kernel, dropout) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, features, lengths):
        x, mask = self.normalize(features, lengths)
        x = self.proj(x) * mask
        for i, block in enumerate(self.blocks):
            if i == self.subsample_after and self.stride > 1:
                # keep every stride-th frame; exact for padded batches, unlike pooling
                x, mask = x[:, ::self.stride], mask[:, ::self.stride]
                lengths = (lengths + self.stride - 1) // self.stride
            x = block(x, mask)
        return F.log_softmax(self.head(self.norm(x)), dim=-1), lengths
