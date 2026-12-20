import argparse
import random
import tempfile
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .config import ARTIFACTS, CLASSES, IMAGE_SIZE, MODELS, SEED
from .images import TrashImages, read_splits, split_hash
from .metrics import classification_scores, confusion_matrix
from .models import build_model
from .prepare import write_csv


@torch.inference_mode()
def extract_features(model, dataset, device, batch_size, augmented_passes=0):
    features, labels = [], []
    model.eval()
    for index in range(1 + augmented_passes):
        dataset.augment = index > 0
        print(f"  ImageNet features: pass {index + 1}/{1 + augmented_passes}, {len(dataset)} images", flush=True)
        for images, targets in DataLoader(dataset, batch_size=batch_size):
            activations = model.features(images.to(device))
            features.append(F.adaptive_avg_pool2d(activations, 1).flatten(start_dim=1).cpu())
            labels.append(targets)
    return torch.cat(features), torch.cat(labels)


@torch.inference_mode()
def validate(model, batches, device):
    model.eval()
    targets, predictions = [], []
    for inputs, labels in batches:
        logits = model(inputs.to(device))
        targets.append(labels)
        predictions.append(logits.argmax(dim=1).cpu())
    matrix = confusion_matrix(torch.cat(targets).numpy(), torch.cat(predictions).numpy())
    return classification_scores(matrix)


def train(args):
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = read_splits()
    manifest_hash = split_hash()
    training = TrashImages(splits["train"])
    validation = TrashImages(splits["val"])
    class_counts = training.targets.bincount(minlength=len(CLASSES)).float()
    if class_counts.min() == 0:
        raise ValueError("Every class must have examples in training.")
    weights = (class_counts.sum() / class_counts).sqrt()
    loss_function = nn.CrossEntropyLoss(weight=(weights / weights.mean()).to(device))

    transfer = args.model == "mobilenetv2"
    model = build_model(args.model, pretrained=transfer).to(device)
    learner = model
    augmented_passes = 0
    if transfer:
        model.features.requires_grad_(False)
        augmented_passes = 2 if args.augment else 0
        print(f"Building MobileNetV2 feature cache on {device}", flush=True)
        train_features, train_targets = extract_features(model, training, device, args.batch_size, augmented_passes)
        val_features, val_targets = extract_features(model, validation, device, args.batch_size)
        # Copy outside inference mode so autograd can use the feature tensors.
        training = TensorDataset(train_features.clone(), train_targets.clone())
        validation = TensorDataset(val_features.clone(), val_targets.clone())
        learner = model.classifier
    else:
        training.augment = args.augment

    train_batches = DataLoader(
        training, batch_size=args.batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    val_batches = DataLoader(validation, batch_size=args.batch_size)
    optimizer = torch.optim.AdamW(learner.parameters(), lr=0.003 if transfer else 0.0015, weight_decay=0.0005)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
    history = []
    best_f1, best_epoch = -1.0, 0
    model_dir = args.output_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = model_dir / f"{args.model}.pt"
    print(f"Training {MODELS[args.model]} on {device}, seed {args.seed}", flush=True)

    with tempfile.TemporaryDirectory(dir=model_dir) as scratch:
        staged = Path(scratch) / checkpoint_path.name
        for epoch in range(1, args.epochs + 1):
            learner.train()
            training_loss = 0.0
            for inputs, targets in train_batches:
                optimizer.zero_grad(set_to_none=True)
                loss = loss_function(learner(inputs.to(device)), targets.to(device))
                loss.backward()
                optimizer.step()
                training_loss += loss.item() * len(targets)

            scores = validate(learner, val_batches, device)
            macro_f1 = scores["macro_f1"]
            history.append({
                "epoch": epoch,
                "train_loss": training_loss / len(training),
                "val_accuracy": scores["accuracy"],
                "val_macro_f1": macro_f1,
                "learning_rate": optimizer.param_groups[0]["lr"],
            })
            print(f"Epoch {epoch:02d}/{args.epochs}  loss {history[-1]['train_loss']:.4f}  val macro-F1 {macro_f1:.4f}", flush=True)
            if macro_f1 > best_f1:
                best_f1, best_epoch = macro_f1, epoch
                torch.save({
                    "model": args.model,
                    "classes": list(CLASSES),
                    "image_size": IMAGE_SIZE,
                    "split_sha256": manifest_hash,
                    "seed": args.seed,
                    "epoch": epoch,
                    "val_accuracy": scores["accuracy"],
                    "val_macro_f1": macro_f1,
                    "batch_size": args.batch_size,
                    "augmentation": args.augment,
                    "augmented_feature_passes": augmented_passes,
                    "weights": model.state_dict(),
                }, staged)
            scheduler.step(macro_f1)
            if epoch - best_epoch >= 7:
                print("Stopping after seven epochs without a better validation macro-F1.", flush=True)
                break
        staged.replace(checkpoint_path)

    write_csv(args.output_dir / "history" / f"{args.model}.csv", history)
    print(f"Saved {checkpoint_path.name}: epoch {best_epoch}, validation Macro-F1 {best_f1:.4f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train and save a TrashNet image classifier.")
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--augment", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS)
    args = parser.parse_args()
    if args.epochs is None:
        args.epochs = 22 if args.model == "cnn" else 35
    if min(args.epochs, args.batch_size, args.threads) < 1:
        parser.error("Epochs, batch size, and thread count must be positive.")
    train(args)
