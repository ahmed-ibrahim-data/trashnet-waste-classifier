from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
ARTIFACTS = ROOT / "artifacts"
MANIFEST = DATA / "splits.csv"
IMAGE_SIZE = 160
SEED = 42
CLASSES = ("cardboard", "glass", "metal", "paper", "plastic", "trash")
CLASS_NAMES_AR = ("كرتون", "زجاج", "معدن", "ورق", "بلاستيك", "مخلفات أخرى")
CLASS_COUNTS = dict(zip(CLASSES, (403, 501, 410, 594, 482, 137)))
MODELS = {"cnn": "CNN", "mobilenetv2": "MobileNetV2"}
