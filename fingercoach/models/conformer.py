"""Model A: Conformer-lite CTC recognizer.

Data flow for a batch of B clips padded to T frames (defaults in brackets):

    features [B, T, 84]                  per-frame hand features from preprocess.featurize
      -> standardize, zero padding       CTCModel.normalize (train-set mean / std)
      -> linear 84 -> 192                [B, T, 192]
      -> conv block                      full frame rate: fast handshape transitions
      -> keep every 2nd frame            [B, T', 192] with T' = ceil(T / 2)
      -> conv block                      (conv_depth = 2 blocks in total)
      -> 4 x Conformer block             local + global context, [B, T', 192]
      -> linear 192 -> 60                one score per token: blank + 59 characters
      -> log_softmax                     [B, T', 60], what CTC loss and decoding expect

Why this design:

- Fingerspelling is about 8 frames per letter at 30 fps. Halving the frame rate
  leaves about 4 output steps per letter, enough for CTC (it needs at least one
  step per letter, plus a blank between repeated letters), and makes attention
  4x cheaper.
- The convolutional front end sees short windows (each block +-5 frames) at
  the full frame rate, before subsampling throws half of the frames away.
- Each Conformer block (Gulati et al., 2020) combines self-attention, which
  relates every step to every other step of the clip (context for the implicit
  "spelling model": what letters usually follow which), with a depthwise
  convolution that models the local shape of each letter (+-7 steps, about
  +-0.5 s).

Two changes from the original Conformer:

- Rotary position embeddings (RoFormer, Su et al., 2021) on queries and keys
  instead of Transformer-XL relative positions. The attention score between
  two frames then depends only on their distance, not on where they are in the
  clip, so a letter is recognized the same way at the start or the end of a
  recording. They add no parameters.
- LayerNorm instead of BatchNorm in the convolution module. BatchNorm mixes
  statistics across the clips of a batch, including padding; with LayerNorm a
  clip's output never depends on padding or on the other clips. That matters
  because CTC batches mix lengths and the server scores one clip at a time
  (tests/test_conformer.py checks this).

Parameters (defaults), 3,164,028 in total:

    input projection       16,320
    conv block           2 x 150,720
    Conformer block      4 x 708,672 = 2 feed-forward x 222,336 + attention 148,608
                                       + convolution module 115,008 + LayerNorm 384
    CTC head               11,580
"""
import torch
import torch.nn.functional as F
from torch import nn

from .base import CTCModel
from .conv import ConvBlock


def rotary_tables(length, head_dim, device, base=10000.0):
    """cos and sin [length, head_dim / 2] for rotary position embeddings.

    Feature pair k of every query and key vector is rotated by the angle
    position * inv_freq[k]. The frequencies fall geometrically from 1 to
    1/base (radians per step), as in sinusoidal position encodings: fast pairs
    tell neighboring steps apart, slow pairs encode distances of hundreds of steps.
    """
    inv_freq = 1.0 / base ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim)
    angles = torch.arange(length, device=device, dtype=torch.float32)[:, None] * inv_freq  # [length, head_dim / 2]
    return angles.cos(), angles.sin()


def rotate(x, cos, sin):
    """Rotate consecutive feature pairs (x0, x1), (x2, x3), ... of x [B, H, T, D] by position-dependent angles.

    Each pair is treated as a 2D vector and rotated by its angle:
        (a, b) -> (a cos - b sin, a sin + b cos)
    Rotating a query at position i by angle i*w and a key at position j by j*w
    makes their dot product depend only on (i - j)*w: the absolute positions
    cancel, so attention sees relative distance only.
    """
    x1, x2 = x[..., 0::2], x[..., 1::2]  # the two halves of every pair, each [B, H, T, D / 2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)  # match float16 under mixed precision
    # stack -> [B, H, T, D / 2, 2], flatten -> [B, H, T, D] with the pairs back in their original slots
    return torch.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1).flatten(-2)


class FeedForward(nn.Module):
    """Pre-norm position-wise MLP: LayerNorm, expand to mult * dim, SiLU, project back.

    Applied to every time step independently; it transforms features but does
    not mix information across time (attention and convolution do that).
    """

    def __init__(self, dim, mult, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, mult * dim), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(mult * dim, dim), nn.Dropout(dropout))

    def forward(self, x):  # [B, T, C] -> [B, T, C]
        return self.net(x)


class SelfAttention(nn.Module):
    """Pre-norm multi-head self-attention with rotary positions; padded steps are never attended to.

    Every step builds a query ("what am I looking for"), a key ("what do I
    contain") and a value ("what do I pass on"). Each step's output is the
    average of all values, weighted by softmax(query . key / sqrt(head_dim)).
    With 4 heads, 4 independent attention patterns run in parallel on 48-dim
    slices of the 192 features, e.g. one can follow the previous letter while
    another looks at the whole word.
    """

    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads or (dim // heads) % 2:
            raise ValueError("dim must split into heads of even size")  # rotary embeddings rotate feature pairs
        self.heads = heads
        self.dropout = dropout
        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)  # queries, keys and values from one matrix multiplication
        self.out = nn.Linear(dim, dim)  # mixes the heads back together
        self.drop = nn.Dropout(dropout)

    def forward(self, x, key_mask, cos, sin):
        # x [B, T, C]; key_mask [B, 1, 1, T] bool, True for real steps; cos, sin [T, C / heads / 2]
        b, t, c = x.shape
        # [B, T, 3C] -> [B, T, 3, H, C/H] -> [3, B, H, T, C/H]: split into q, k, v, one sequence per head
        q, k, v = self.qkv(self.norm(x)).view(b, t, 3, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        q, k = rotate(q, cos, sin), rotate(k, cos, sin)  # positions enter through q and k only
        # softmax(q k^T / sqrt(C/H)) v. The mask hides padded keys (columns), so no real step attends to
        # padding; padded queries (rows) produce values that are zeroed later by the block's mask.
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=key_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        # [B, H, T, C/H] -> [B, T, H, C/H] -> [B, T, C]: concatenate the heads
        return self.drop(self.out(y.transpose(1, 2).reshape(b, t, c)))


class ConvModule(nn.Module):
    """Conformer convolution module: local patterns in time, about +-0.5 s around each step.

        LayerNorm -> pointwise linear to 2C -> GLU (gate, back to C) -> depthwise conv over time
        -> LayerNorm -> SiLU -> pointwise linear

    GLU splits the 2C features into values and gates and returns values *
    sigmoid(gates): the block learns which features to let through. The
    depthwise convolution filters each feature channel over time separately
    (kernel 15 steps = +-7 steps = about +-14 frames), which is cheap: 15
    weights per channel instead of 15 * C.
    """

    def __init__(self, dim, kernel, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.pointwise_in = nn.Linear(dim, 2 * dim)
        self.depthwise = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)  # groups=dim: one filter per channel
        self.mid_norm = nn.LayerNorm(dim)  # BatchNorm in the original; see the module docstring
        self.pointwise_out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, mask):  # x [B, T, C], mask [B, T, 1] float, 1 for real steps
        # Zero the padded steps *before* the convolution: otherwise the last real steps of a short
        # clip would see the (nonzero) values computed at padded positions.
        y = F.glu(self.pointwise_in(self.norm(x)), dim=-1) * mask
        y = self.depthwise(y.transpose(1, 2)).transpose(1, 2)  # Conv1d wants [B, C, T]
        return self.drop(self.pointwise_out(F.silu(self.mid_norm(y))))


class ConformerBlock(nn.Module):
    """One Conformer block ("macaron" layout): two half-step feed-forward layers around
    attention and convolution, each wrapped in a residual connection.

        x = x + 1/2 FFN(x)
        x = x + MHSA(x)          global context: any step can look at any other
        x = x + Conv(x)          local context: the shape and motion of one letter
        x = x + 1/2 FFN(x)
        x = LayerNorm(x)

    Residual connections (x + f(x)) let every sub-layer learn a correction to
    its input, which keeps deep stacks trainable. Every sub-layer normalizes
    its own input (pre-norm), which makes training stable at lr 2e-3.
    """

    def __init__(self, dim, heads, ff_mult, kernel, dropout):
        super().__init__()
        self.ff1 = FeedForward(dim, ff_mult, dropout)
        self.attn = SelfAttention(dim, heads, dropout)
        self.conv = ConvModule(dim, kernel, dropout)
        self.ff2 = FeedForward(dim, ff_mult, dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x, mask, key_mask, cos, sin):  # [B, T, C] -> [B, T, C]
        x = x + 0.5 * self.ff1(x)
        x = x + self.attn(x, key_mask, cos, sin)
        x = x + self.conv(x, mask)
        x = x + 0.5 * self.ff2(x)
        return self.norm(x) * mask  # keep padded steps at exactly zero


class ConformerCTC(CTCModel):
    """Convolutional front end (`conv_depth` blocks, subsampling by `stride` after the
    first) followed by `depth` Conformer blocks and a linear CTC head.

    Arguments: dim = feature width everywhere; heads = attention heads (dim /
    heads must be even); ff_mult = feed-forward expansion; conv_kernel = kernel
    of the front-end blocks (in frames); kernel = kernel of the Conformer
    convolution modules (in subsampled steps); dropout everywhere.

    Output-length contract (used by the dataset's CTC length check and by the
    scorer to map steps to times): out_lengths = ceil(lengths / stride), and
    output step s corresponds to input frame s * stride.
    """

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
        # features [B, T, 84] (zero-padded), lengths [B] real frames per clip
        x, mask = self.normalize(features, lengths)  # standardized features, mask [B, T, 1]
        x = self.proj(x) * mask  # [B, T, dim]
        if self.front:
            x = self.front[0](x, mask)  # one conv block at the full frame rate
        if self.ctc_stride > 1:
            # Keep every stride-th frame. Unlike pooling, a frame's value never depends on padding,
            # so a padded batch gives exactly the same output as each clip alone.
            x, mask = x[:, ::self.ctc_stride], mask[:, ::self.ctc_stride]  # [B, T', dim]
            lengths = (lengths + self.ctc_stride - 1) // self.ctc_stride  # ceil(T / stride)
        for block in self.front[1:]:
            x = block(x, mask)
        key_mask = mask[:, None, None, :, 0].bool()  # [B, 1, 1, T']: broadcast over heads and queries
        cos, sin = rotary_tables(x.shape[1], x.shape[2] // self.heads, x.device)  # shared by all blocks
        for block in self.blocks:
            x = block(x, mask, key_mask, cos, sin)
        # Per-step log-probabilities over blank + characters. CTC sums over every alignment of the
        # label to these steps, so the model never needs to know where each letter starts.
        return F.log_softmax(self.head(x), dim=-1), lengths
