"""Model B: convolutional front end + 3-layer GRU CTC recognizer, plus a streaming variant.

Data flow for a batch of B clips padded to T frames (defaults in brackets):

    features [B, T, 84]                  per-frame hand features from preprocess.featurize
      -> standardize, zero padding       CTCModel.normalize (train-set mean / std)
      -> linear 84 -> 192                [B, T, 192]
      -> conv block                      full frame rate: fast handshape transitions
      -> keep every 2nd frame            [B, T', 192] with T' = ceil(T / 2)
      -> conv block                      (conv_depth = 2 blocks in total)
      -> 3-layer GRU                     bidirectional: 2 x 240 = 480 features per step
      -> LayerNorm, linear -> 60         one score per token: blank + 59 characters
      -> log_softmax                     [B, T', 60], what CTC loss and decoding expect

The front end is the same as model A's, so A and B differ only in the sequence
encoder: four Conformer blocks (attention + convolution) against a recurrent
network. Both have about 3M parameters.

Two variants share this code (`bidirectional`):

- Bidirectional (default, "model B"). Every output step sees the whole clip,
  as in model A. Clips are packed before the GRU, so the backward direction
  never runs over padding: a padded batch gives exactly the outputs of each
  clip alone (tests/test_bigru.py checks this).
- Unidirectional (bidirectional=False): the streaming variant for a live
  preview. The front-end convolutions become causal (they look only at the
  current and earlier frames) and the GRU runs forward only, so output step s
  depends only on input frames 0..stride*s. `stream` consumes a clip in chunks
  and returns the new output steps; concatenated, they equal `forward` on the
  whole clip. Caveat: stage-1 preprocessing (preprocess.normalize_clip) uses
  clip-level medians, so a live caller normalizes the frames seen so far.

Parameters (defaults): bidirectional 3,051,900; unidirectional (hidden 400) 2,980,220.
"""
import torch
import torch.nn.functional as F
from torch import nn

from .base import CTCModel
from .conv import ConvBlock

DEFAULT_HIDDEN = {True: 240, False: 400}  # about 3M parameters either way


class CausalConvBlock(ConvBlock):
    """ConvBlock whose depthwise convolution sees only the current and the kernel - 1 earlier steps.

    forward(x, mask, context) -> (output, new context). `context` [B, kernel - 1, C]
    holds the block's normalized inputs at the steps before x (zeros at the start
    of a clip, the same as the left padding of an offline pass), so a clip can be
    processed in chunks. Padded steps sit at the end and are never looked at.
    """

    def __init__(self, dim, kernel, dropout):
        super().__init__(dim, kernel, dropout)
        self.depthwise.padding = (0,)  # padding is added on the left only, from `context`
        self.context = kernel - 1

    def forward(self, x, mask, context=None):  # x [B, T, C], mask [B, T, 1]
        y = self.norm(x) * mask
        if context is None:
            context = y.new_zeros(y.shape[0], self.context, y.shape[2])
        if y.shape[1] == 0:
            return x, context
        full = torch.cat([context, y], dim=1)
        z = self.depthwise(full.transpose(1, 2)).transpose(1, 2)
        return (x + self.mlp(z)) * mask, full[:, full.shape[1] - self.context:]


class GRUCTC(CTCModel):
    """Front end of `conv_depth` conv blocks (subsampling by `stride` after the first),
    a `layers`-deep GRU and a linear CTC head.

    Arguments: dim = front-end width; hidden = GRU size per direction (default
    240 bidirectional, 400 unidirectional); conv_kernel = front-end kernel in
    frames; dropout everywhere, including between GRU layers.

    Output-length contract (as model A): out_lengths = ceil(lengths / stride),
    and output step s corresponds to input frame s * stride.
    """

    def __init__(self, num_features, vocab_size, dim=192, conv_depth=2, hidden=None, layers=3, conv_kernel=11,
                 stride=2, dropout=0.1, bidirectional=True):
        super().__init__(num_features, vocab_size)
        if not isinstance(stride, int) or stride < 1:
            raise ValueError("stride must be a positive integer")
        self.ctc_stride = stride
        self.bidirectional = bidirectional
        hidden = hidden or DEFAULT_HIDDEN[bidirectional]
        block = ConvBlock if bidirectional else CausalConvBlock
        self.proj = nn.Linear(num_features, dim)
        self.front = nn.ModuleList(block(dim, conv_kernel, dropout) for _ in range(conv_depth))
        self.rnn = nn.GRU(dim, hidden, num_layers=layers, batch_first=True, bidirectional=bidirectional,
                          dropout=dropout if layers > 1 else 0.0)
        out = hidden * (2 if bidirectional else 1)
        self.norm = nn.LayerNorm(out)
        self.head = nn.Linear(out, vocab_size)

    def _block(self, i, x, mask, contexts=None):
        if self.bidirectional:
            return self.front[i](x, mask)
        x, context = self.front[i](x, mask, None if contexts is None else contexts[i])
        if contexts is not None:
            contexts[i] = context
        return x

    def _rnn(self, x, lengths):
        """GRU over the real steps of each clip. Packing keeps the backward direction off the padding;
        ONNX export (one unpadded clip) skips it, since packed sequences do not export."""
        if not self.bidirectional or torch.onnx.is_in_onnx_export():
            return self.rnn(x)[0]
        packed = nn.utils.rnn.pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        out, _ = self.rnn(packed)
        return nn.utils.rnn.pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])[0]

    def forward(self, features, lengths):
        # features [B, T, 84] (zero-padded), lengths [B] real frames per clip
        x, mask = self.normalize(features, lengths)
        x = self.proj(x) * mask
        if self.front:
            x = self._block(0, x, mask)  # full frame rate
        if self.ctc_stride > 1:
            # keep every stride-th frame: exact for padded batches, unlike pooling
            x, mask = x[:, ::self.ctc_stride], mask[:, ::self.ctc_stride]
            lengths = (lengths + self.ctc_stride - 1) // self.ctc_stride
        for i in range(1, len(self.front)):
            x = self._block(i, x, mask)
        x = self._rnn(x, lengths) * mask
        return F.log_softmax(self.head(self.norm(x)), dim=-1), lengths

    @torch.no_grad()
    def stream(self, features, state=None):
        """Incremental inference with the unidirectional variant.

        features [B, n, F]: the next n frames of B unpadded clips (n may be 0);
        state: None at the start of a clip, then the state returned by the
        previous call. Returns (log_probs [B, n', V] for the new output steps,
        new state). Feature deltas need the previous frame, so featurize the
        frames seen so far and pass the new rows.
        """
        if self.bidirectional:
            raise RuntimeError("stream needs the unidirectional variant (bidirectional=False)")
        if state is None:
            state = dict(frames=0, contexts=[None] * len(self.front), hidden=None)
        b, n = features.shape[:2]
        x, mask = self.normalize(features, torch.full((b,), n, device=features.device))
        x = self.proj(x) * mask
        contexts = list(state["contexts"])
        if self.front:
            x = self._block(0, x, mask, contexts)
        first = -state["frames"] % self.ctc_stride  # first new frame whose clip index is a multiple of stride
        x, mask = x[:, first::self.ctc_stride], mask[:, first::self.ctc_stride]
        for i in range(1, len(self.front)):
            x = self._block(i, x, mask, contexts)
        hidden = state["hidden"]
        if x.shape[1]:
            x, hidden = self.rnn(x, hidden)
            log_probs = F.log_softmax(self.head(self.norm(x)), dim=-1)
        else:  # no new output step in this chunk
            log_probs = x.new_zeros(b, 0, self.vocab_size)
        return log_probs, dict(frames=state["frames"] + n, contexts=contexts, hidden=hidden)
