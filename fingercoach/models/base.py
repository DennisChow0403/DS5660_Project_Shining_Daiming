"""Interface shared by all recognizers (conv baseline, model A, model B)."""
import torch
from torch import nn


class CTCModel(nn.Module):
    """forward(features [B, T, F], lengths [B]) -> (log_probs [B, T', V], out_lengths [B]).

    log_probs are log-softmax over the vocabulary with the CTC blank at index 0.
    Train-set feature mean/std are stored as buffers, so they travel with
    checkpoints and ONNX exports; subclasses call `self.normalize` first.
    """

    def __init__(self, num_features, vocab_size):
        super().__init__()
        self.num_features = num_features
        self.vocab_size = vocab_size
        self.register_buffer("feature_mean", torch.zeros(num_features))
        self.register_buffer("feature_std", torch.ones(num_features))

    def set_feature_stats(self, mean, std):
        self.feature_mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.feature_std.copy_(torch.as_tensor(std, dtype=torch.float32).clamp_min(1e-4))

    def normalize(self, features, lengths):
        """Standardize features and zero the padding. Returns (x, mask [B, T, 1])."""
        mask = sequence_mask(lengths, features.shape[1]).unsqueeze(-1)
        return (features - self.feature_mean) / self.feature_std * mask, mask


def sequence_mask(lengths, max_length):
    """[B, max_length] float mask, 1 for real frames."""
    return (torch.arange(max_length, device=lengths.device)[None] < lengths[:, None]).float()
