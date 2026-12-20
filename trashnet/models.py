import torch

from .cnn import build_cnn
from .config import ARTIFACTS, CLASSES, IMAGE_SIZE, MODELS
from .mobilenet import build_mobilenet


def build_model(name, pretrained=False):
    if name not in MODELS:
        raise ValueError(f"Unknown model: {name}")
    return build_cnn() if name == "cnn" else build_mobilenet(pretrained)


def load_checkpoint(name, artifacts=ARTIFACTS, device="cpu"):
    path = artifacts / "models" / f"{name}.pt"
    if not path.is_file():
        raise FileNotFoundError(f"Missing trained model. Run python -m trashnet.train {name}.")
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    expected = (name, list(CLASSES), IMAGE_SIZE)
    actual = (checkpoint["model"], checkpoint["classes"], checkpoint["image_size"])
    if actual != expected:
        raise ValueError(f"Checkpoint configuration does not match the project: {path}")
    model = build_model(name).to(device)
    model.load_state_dict(checkpoint.pop("weights"))
    return model.eval(), checkpoint
