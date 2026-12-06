"""Model registry: conv baseline, model A ("conformer"), model B ("bigru"; its streaming
variant is "bigru" with model_args {"bidirectional": false})."""
import torch

from .bigru import GRUCTC
from .conformer import ConformerCTC
from .conv import ConvCTC

MODELS = {"conv": ConvCTC, "conformer": ConformerCTC, "bigru": GRUCTC}


def build_model(name, num_features, vocab_size, **kwargs):
    return MODELS[name](num_features, vocab_size, **kwargs)


def load_model(path, device="cpu"):
    """Rebuild a model from a checkpoint written by fingercoach.train. Returns (model, tokens, config)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model = build_model(config["model"], ckpt["num_features"], len(ckpt["tokens"]), **config["model_args"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["tokens"], config
