import argparse
import csv
import json
import shutil
from html import escape

import matplotlib
import numpy as np
import torch
from torch.utils.data import DataLoader

from .config import ARTIFACTS, CLASSES, CLASS_NAMES_AR, DATA, MODELS
from .images import TrashImages, read_splits, split_hash
from .metrics import classification_scores, confusion_matrix
from .models import load_checkpoint
from .prepare import write_csv

matplotlib.use("Agg")
import matplotlib.pyplot as plt

PALETTE = {"cnn": "#28649b", "mobilenetv2": "#087051"}


@torch.inference_mode()
def predict(model, batches):
    return torch.cat([model(images).softmax(dim=1) for images, _ in batches]).numpy()


def plot_matrices(results, destination):
    figure, panels = plt.subplots(1, 2, figsize=(11, 5.6), layout="constrained")
    for panel, (name, scores) in zip(panels, results.items()):
        matrix = np.asarray(scores["confusion_matrix"])
        fractions = matrix / matrix.sum(axis=1, keepdims=True)
        panel.imshow(fractions, cmap="Greens", vmin=0, vmax=1)
        panel.set_title(f"{MODELS[name]}   ·   Macro-F1 {scores['macro_f1']:.1%}", pad=12)
        panel.set_xticks(range(len(CLASSES)), CLASSES, rotation=35, ha="right")
        panel.set_yticks(range(len(CLASSES)), CLASSES)
        panel.set_xlabel("Predicted class")
        panel.set_ylabel("True class")
        for (row, column), count in np.ndenumerate(matrix):
            color = "white" if fractions[row, column] > 0.55 else "#14382e"
            panel.text(column, row, str(count), ha="center", va="center", color=color)
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def plot_learning_curves(results, destination):
    figure, panel = plt.subplots(figsize=(9, 4.3), layout="constrained")
    for name, scores in results.items():
        with (ARTIFACTS / "history" / f"{name}.csv").open(newline="", encoding="utf-8") as source:
            history = list(csv.DictReader(source))
        epochs = [int(row["epoch"]) for row in history]
        values = [float(row["val_macro_f1"]) for row in history]
        color = PALETTE[name]
        panel.plot(epochs, values, label=MODELS[name], color=color, linewidth=2)
        panel.scatter(scores["selected_epoch"], scores["val_macro_f1"], color=color, zorder=3)
    panel.set(xlabel="Epoch", ylabel="Validation Macro-F1", ylim=(0, 1))
    panel.grid(axis="y", color="#e2e8e5")
    panel.spines[["top", "right"]].set_visible(False)
    panel.legend(loc="lower right")
    figure.savefig(destination, dpi=160)
    plt.close(figure)


def top_errors(matrix):
    matrix = np.asarray(matrix).copy()
    np.fill_diagonal(matrix, 0)
    errors = [(int(count), CLASSES[row], CLASSES[column]) for (row, column), count in np.ndenumerate(matrix) if count]
    return [
        {"actual": actual, "predicted": predicted, "count": count}
        for count, actual, predicted in sorted(errors, reverse=True)[:3]
    ]


def save_examples(test_rows):
    folder = ARTIFACTS / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    first_per_class = {}
    for row in test_rows:
        first_per_class.setdefault(row["label"], row)
    for label, row in first_per_class.items():
        shutil.copyfile(DATA / row["path"], folder / f"{label}.jpg")


def write_report(metrics, path):
    labels_ar = dict(zip(CLASSES, CLASS_NAMES_AR))
    models = metrics["models"]
    selected = metrics["selected_model"]
    model_rows = "".join(
        f"<tr><th>{MODELS[name]}</th><td>{score['val_macro_f1']:.2%}</td>"
        f"<td>{score['accuracy']:.2%}</td><td>{score['macro_f1']:.2%}</td></tr>"
        for name, score in models.items()
    )
    class_rows = "".join(
        f"<tr><th>{labels_ar[label]}</th><td>{models[selected]['per_class'][label]['support']}</td>"
        + "".join(f"<td>{score['per_class'][label]['f1']:.2%}</td>" for score in models.values())
        + "</tr>"
        for label in CLASSES
    )
    confusion_rows = "".join(
        f"<li>{labels_ar[item['actual']]} اتصنّف {labels_ar[item['predicted']]} في {item['count']} صور.</li>"
        for item in models[selected]["top_errors"]
    )
    selected_name = escape(MODELS[selected])
    content = f"""<!doctype html>
<html lang="ar" dir="rtl">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>نتائج تصنيف المخلفات</title>
<style>
  * {{box-sizing: border-box;}}
  body {{margin:0;background:#f1f5f0;color:#182e25;font:16px/1.8 Tahoma,Arial,sans-serif;}}
  main {{width:min(1040px,calc(100% - 32px));margin:24px auto 40px;}}
  header,section {{padding:clamp(16px,4vw,32px);border-radius:16px;margin-bottom:16px;}}
  header {{background:#124535;color:#fff;}}
  h1,h2 {{margin:0 0 8px;line-height:1.45;}}
  p {{margin:0;}}
  section {{background:white;border:1px solid #d8e5db;}}
  table {{width:100%;border-collapse:collapse;text-align:right;}}
  td,th {{padding:8px;border-bottom:1px solid #e1e9e2;}}
  td {{font-variant-numeric:tabular-nums;}}
  figure {{margin:0;}}
  img {{width:100%;height:auto;display:block;}}
  a {{color:#175c43;}}
  @media(max-width:560px) {{td,th {{padding:6px;font-size:.85rem;overflow-wrap:anywhere;}}}}
</style>
</head>
<body><main>
<header>
  <h1>نتائج تصنيف المخلفات</h1>
  <p>اختبرنا الموديلين على نفس {metrics['test_images']} صورة. الموديل الافتراضي في الديمو هو <bdi>{selected_name}</bdi>، واتحدد بأعلى Macro-F1 على مجموعة التحقق.</p>
</header>
<section>
  <h2>مقارنة الموديلين</h2>
  <table><thead><tr><th>الموديل</th><th>Macro-F1 على التحقق</th><th>الدقة على الاختبار</th><th>Macro-F1 على الاختبار</th></tr></thead>
  <tbody>{model_rows}</tbody></table>
</section>
<section>
  <h2>درجة F1 لكل فئة على الاختبار</h2>
  <table><thead><tr><th>الفئة</th><th>عدد الصور</th><th>CNN</th><th>MobileNetV2</th></tr></thead>
  <tbody>{class_rows}</tbody></table>
</section>
<section>
  <h2>أخطاء التصنيف</h2>
  <p>كل صف يمثل الفئة الحقيقية وكل عمود يمثل توقع الموديل. الأرقام داخل الخانات هي عدد الصور.</p>
  <figure><img alt="مصفوفة أخطاء التصنيف لكل موديل" src="confusion-matrices.png"></figure>
  <ul>{confusion_rows}</ul>
</section>
<section>
  <h2>أداء التحقق أثناء التدريب</h2>
  <p>النقطة على كل منحنى بتوضح الجولة اللي اتحفظ عندها الموديل.</p>
  <figure><img alt="منحنيات Macro-F1 على مجموعة التحقق" src="learning-curves.png"></figure>
</section>
<section>
  <h2>الداتا وطريقة الاختبار</h2>
  <p>استبعدنا {metrics['excluded_images']} صور متطابقة عليها تصنيفات متعارضة، واستخدمنا تقسيمة ثابتة ببذرة {metrics['split_seed']}. الصور الأصلية اتصورت على خلفية بيضاء، والنتائج هنا على صور الاختبار من نفس الداتا. <a href="https://github.com/garythung/trashnet#dataset">مصدر داتا TrashNet</a></p>
</section>
</main></body></html>
"""
    path.write_text(content, encoding="utf-8")


def evaluate(threads):
    torch.set_num_threads(threads)
    splits = read_splits()
    source = json.loads((DATA / "summary.json").read_text(encoding="utf-8"))
    test_rows = splits["test"]
    dataset = TrashImages(test_rows)
    batches = DataLoader(dataset, batch_size=48)
    results, predictions = {}, {}
    digest = split_hash()

    for name in MODELS:
        model, metadata = load_checkpoint(name)
        if metadata["split_sha256"] != digest:
            raise ValueError(f"{MODELS[name]} was trained on a different split. Retrain it on the current data.")
        probabilities = predict(model, batches)
        matrix = confusion_matrix(dataset.targets.numpy(), probabilities.argmax(axis=1))
        scores = classification_scores(matrix)
        scores.update({
            "val_macro_f1": metadata["val_macro_f1"],
            "selected_epoch": metadata["epoch"],
            "confusion_matrix": matrix.tolist(),
            "top_errors": top_errors(matrix),
        })
        results[name] = scores
        predictions[name] = probabilities
        print(f"{MODELS[name]}: test accuracy {scores['accuracy']:.2%}, Macro-F1 {scores['macro_f1']:.2%}", flush=True)

    selected = max(results, key=lambda name: results[name]["val_macro_f1"])
    metrics = {
        "selected_model": selected,
        "selection_metric": "validation macro-F1",
        "test_images": len(test_rows),
        "split_seed": source["seed"],
        "split_sha256": digest,
        "excluded_images": sum(source["excluded"].values()),
        "models": results,
    }
    prediction_rows = []
    for index, row in enumerate(test_rows):
        record = {"path": row["path"], "label": row["label"]}
        for name, probabilities in predictions.items():
            label = int(probabilities[index].argmax())
            record[f"{name}_prediction"] = CLASSES[label]
            record[f"{name}_score"] = f"{probabilities[index, label]:.6f}"
        prediction_rows.append(record)

    report = ARTIFACTS / "evaluation"
    report.mkdir(parents=True, exist_ok=True)
    write_csv(report / "predictions.csv", prediction_rows)
    plot_matrices(results, report / "confusion-matrices.png")
    plot_learning_curves(results, report / "learning-curves.png")
    save_examples(test_rows)
    write_report(metrics, report / "report.html")
    (report / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(f"Selected {MODELS[selected]} using validation Macro-F1. Report: {report / 'report.html'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare both classifiers on the held-out TrashNet test set.")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Thread count must be positive.")
    evaluate(args.threads)
