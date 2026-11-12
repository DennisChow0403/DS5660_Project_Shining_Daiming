"""Model A: Conformer-lite CTC recognizer.

    features [B, T, 84] -> linear -> conv block -> keep every stride-th frame -> conv blocks
                        -> Conformer blocks -> linear -> log_softmax [B, ceil(T / stride), V]

The convolutional front end (the baseline's depthwise-conv blocks) models short
handshape transitions at the full frame rate and halves the sequence. Each
Conformer block (Gulati et al., 2020) then mixes local and global context:
half-step feed-forward, multi-head self-attention, convolution module,
half-step feed-forward, layer norm. Differences from the original:

- Rotary position embeddings (RoFormer, Su et al., 2021) on queries and keys
  instead of Transformer-XL relative positions: attention scores depend only
  on the distance between frames, so letters are recognized the same way
  anywhere in a clip.
- LayerNorm instead of BatchNorm in the convolution module, so padding and
  batch composition never change a clip's output (CTC batches mix lengths,
  and the server scores one clip at a time).
"""
import torch
import torch.nn.functional as F
from torch import nn

from .base import CTCModel
from .conv import ConvBlock


def rotary_tables(length, head_dim, device, base=10000.0):
    """cos and sin [length, head_dim / 2] for rotary position embeddings."""
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv_freq
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    """Rotate consecutive feature pairs of x [B, H, T, D] by position-dependent angles."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class FeedForward(nn.Module):
    def __init__(self, dim, mult, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, mult * dim), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(mult * dim, dim), nn.Dropout(dropout))

    def forward(self, x):
        return self.net(x)


class SelfAttention(nn.Module):
    """Pre-norm multi-head self-attention with rotary positions; padded frames are never attended to."""

    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads or (dim // heads) % 2:
            raise ValueError("dim must split into heads of even size")
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_mask, cos, sin):  # x [B, T, C], key_mask [B, 1, 1, T] bool
        b, t, c = x.shape
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.drop(self.out(y.transpose(1, 2).reshape(b, t, c)))


class ConvModule(nn.Module):
    """Pointwise conv + GLU, depthwise temporal conv, LayerNorm + SiLU, pointwise conv."""

    def __init__(self, dim, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pointwise_in = nn.Linear(dim, 2 * dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.mid_norm = nn.LayerNorm(dim)
        self.pointwise_out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):  # mask [B, T, 1]
        y = F.glu(self.pointwise_in(self.norm(x)), dim=-1) * mask
        y = self.depthwise(y.transpose(1, 2)).transpose(1, 2)
        return self.drop(self.pointwise_out(F.silu(self.mid_norm(y))))


class ConformerBlock(nn.Module):
    def __init__(self, dim, heads, ff_mult, kernel, dropout):
        super().__init__()
        self.ff1 = FeedForward(dim, ff_mult, dropout)
        self.attn = SelfAttention(dim, heads, dropout)
        self.conv = ConvModule(dim, kernel, dropout)
        self.ff2 = FeedForward(dim, ff_mult, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask, key_mask, cos, sin):
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(x, key_mask, cos, sin)
        x = x + self.conv(x, mask)
        x = x + 0.5 * self.ff2(x)
        return self.norm(x) * mask


class ConformerCTC(CTCModel):
    """Convolutional front end (`conv_depth` blocks, subsampling by `stride` after the
    first) followed by `depth` Conformer blocks and a linear CTC head."""

    def __init__(self, num_features, vocab_size, dim=192, conv_depth=2, depth=4, heads=4, ff_mult=3,
                 conv_kernel=11, kernel=15, stride=2, dropout=0.1):
        super().__init__(num_features, vocab_size)
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        self.ctc_stride = stride
        self.heads = heads
        self.proj = nn.Linear(num_features, dim)
        self.front = nn.ModuleList(ConvBlock(dim, conv_kernel, dropout) for _ in range(conv_depth))
        self.blocks = nn.ModuleList(ConformerBlock(dim, heads, ff_mult, kernel, dropout) for _ in range(depth))
        self.head = nn.Linear(dim, vocab_size)

    def forward(self, features, lengths):
        x, mask = self.normalize(features, lengths)
        x = self.proj(x) * mask
        if self.front:
            x = self.front[0](x, mask)
        if self.ctc_stride > 1:
            # keep every stride-th frame: exact for padded batches, unlike pooling
            x, mask = x[:, ::self.ctc_stride], mask[:, ::self.ctc_stride]
            lengths = (lengths + self.ctc_stride - 1) // self.ctc_stride
        for block in self.front[1:]:
            x = block(x, mask)
        key_mask = mask[:, None, None, :, 0].bool()  # [B, 1, 1, T']
        cos, sin = rotary_tables(x.shape[1], x.shape[2] // self.heads, x.device)
        for block in self.blocks:
            x = block(x, mask, key_mask, cos, sin)
        return F.log_softmax(self.head(x), dim=-1), lengths
