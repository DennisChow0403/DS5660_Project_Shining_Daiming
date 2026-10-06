"""Model registry. Model A ("conformer") and model B ("bigru") will register here."""
import torch

from .conv import ConvCTC

MODELS = {"conv": ConvCTC}


def build_model(name, num_features, vocab_size, **kwargs):
    return MODELS[name](num_features, vocab_size, **kwargs)


def load_model(path, device="cpu"):
    """Rebuild a model from a checkpoint written by fingercoach.train. Returns (model, tokens, config)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    config = ckpt["config"]
    model = build_model(config["model"], ckpt["num_features"], len(ckpt["tokens"]), **config["model_args"])
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), ckpt["tokens"], config
