import numpy as np

from .config import CLASSES


def confusion_matrix(targets, predictions):
    classes = len(CLASSES)
    indices = np.asarray(targets, dtype=int) * classes + np.asarray(predictions, dtype=int)
    return np.bincount(indices, minlength=classes * classes).reshape(classes, classes)


def classification_scores(matrix):
    true_positives = matrix.diagonal()
    predicted = matrix.sum(axis=0)
    actual = matrix.sum(axis=1)

    def safe_divide(numerator, denominator):
        return np.divide(numerator, denominator, out=np.zeros(len(CLASSES)), where=denominator != 0)

    precision = safe_divide(true_positives, predicted)
    recall = safe_divide(true_positives, actual)
    f1 = safe_divide(2 * true_positives, predicted + actual)
    return {
        "accuracy": float(true_positives.sum() / matrix.sum()),
        "macro_f1": float(f1.mean()),
        "per_class": {
            label: {"precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
            for label, p, r, f, n in zip(CLASSES, precision, recall, f1, actual)
        },
    }
