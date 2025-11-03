# src/evaluation.py
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve, precision_recall_curve, auc
import numpy as np
import os

def plot_confusion_matrix(y_true, y_pred, labels, outpath=None):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(6,5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('True')
    plt.xlabel('Predicted')
    if outpath:
        dir_name = os.path.dirname(outpath)
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        fig.savefig(outpath, bbox_inches='tight')
    plt.close(fig)
    return fig


def classification_summary(y_true, y_pred):
    return classification_report(y_true, y_pred, digits=4)

def plot_roc(y_true, y_score, outpath=None):
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)
    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f'AUC = {roc_auc:.4f}')
    ax.plot([0,1],[0,1],'--')
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.legend(loc='lower right')
    if outpath:
        fig.savefig(outpath, bbox_inches='tight')
    plt.close(fig)
    return fig, roc_auc
