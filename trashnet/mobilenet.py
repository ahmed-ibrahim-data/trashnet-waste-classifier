import hashlib

import torch
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

from .config import CLASSES, DATA

WEIGHTS_NAME = "mobilenet_v2-7ebf99e0.pth"
WEIGHTS_SHA256 = "7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f"


def build_mobilenet(pretrained=False):
    model = mobilenet_v2(weights=None, num_classes=len(CLASSES))
    if pretrained:
        path = DATA / "pretrained" / WEIGHTS_NAME
        if path.is_file():
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != WEIGHTS_SHA256:
                raise ValueError(f"The ImageNet weights do not match the official file: {path}")
            weights = torch.load(path, weights_only=True, map_location="cpu")
        else:
            torch.hub.set_dir(str(path.parent))
            weights = MobileNet_V2_Weights.IMAGENET1K_V2.get_state_dict(progress=True, check_hash=True)
        feature_weights = {
            key.removeprefix("features."): value
            for key, value in weights.items()
            if key.startswith("features.")
        }
        model.features.load_state_dict(feature_weights)
    return model
