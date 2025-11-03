# src/test_evaluation.py
import os
import numpy as np
from evaluation import plot_confusion_matrix, classification_summary, plot_roc


def test_classification_summary():
    print("=== Test: classification_summary ===")
    y_true = [0, 1, 0, 1, 1]
    y_pred = [0, 1, 0, 0, 1]

    report = classification_summary(y_true, y_pred)
    print(report)
    print("✅ classification_summary executed successfully.\n")


def test_plot_confusion_matrix():
    print("=== Test: plot_confusion_matrix ===")
    y_true = [0, 1, 0, 1, 1]
    y_pred = [0, 1, 0, 0, 1]
    labels = [0, 1]

    out_path = "confusion_matrix.png"
    fig = plot_confusion_matrix(y_true, y_pred, labels, outpath=out_path)

    if os.path.exists(out_path):
        print(f"✅ Confusion matrix saved at: {out_path}")
    else:
        print("❌ Confusion matrix not saved")
    print("✅ plot_confusion_matrix executed successfully.\n")


def test_plot_roc():
    print("=== Test: plot_roc ===")
    y_true = [0, 0, 1, 1, 1, 0, 1, 0]
    y_score = [0.1, 0.2, 0.9, 0.8, 0.7, 0.3, 0.95, 0.25]

    out_path = "roc_curve.png"
    fig, auc_value = plot_roc(y_true, y_score, outpath=out_path)

    print(f"AUC value: {auc_value:.4f}")
    if os.path.exists(out_path):
        print(f"✅ ROC curve saved at: {out_path}")
    else:
        print("❌ ROC curve not saved")
    print("✅ plot_roc executed successfully.\n")


if __name__ == "__main__":
    test_classification_summary()
    test_plot_confusion_matrix()
    test_plot_roc()
    print("🎯 All tests completed successfully.")
