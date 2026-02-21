import numpy as np
from typing import Dict, Tuple
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve

from src.utils.logger import get_logger

logger = get_logger(__name__)


def compute_metrics(
    labels: np.ndarray,
    predictions: np.ndarray,
    probabilities: np.ndarray
) -> Dict[str, float]:
    labels = np.array(labels, dtype=int)
    predictions = np.array(predictions, dtype=int)
    probabilities = np.array(probabilities, dtype=float)
    
    accuracy = accuracy_score(labels, predictions)
    
    tp = np.sum((labels == 1) & (predictions == 1))
    fp = np.sum((labels == 0) & (predictions == 1))
    fn = np.sum((labels == 1) & (predictions == 0))
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    try:
        if len(np.unique(labels)) > 1:
            auc = roc_auc_score(labels, probabilities)
        else:
            auc = 0.5
    except Exception as e:
        logger.warning(f"AUC 计算失败: {e}")
        auc = 0.5
    
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "auc": float(auc)
    }


def compute_roc_curve(
    labels: np.ndarray,
    probabilities: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, float]:
    fpr, tpr, _ = roc_curve(labels, probabilities)
    
    try:
        if len(np.unique(labels)) > 1:
            auc = roc_auc_score(labels, probabilities)
        else:
            auc = 0.5
    except Exception:
        auc = 0.5
    
    return fpr, tpr, auc


def log_metrics(metrics: Dict[str, float], prefix: str = "") -> None:
    prefix_str = f"{prefix} " if prefix else ""
    logger.info(
        f"{prefix_str}结果 - "
        f"Accuracy: {metrics['accuracy']:.4f}, "
        f"Precision: {metrics['precision']:.4f}, "
        f"Recall: {metrics['recall']:.4f}, "
        f"F1: {metrics['f1_score']:.4f}, "
        f"AUC: {metrics['auc']:.4f}"
    )


def log_confusion_matrix(
    labels: np.ndarray,
    predictions: np.ndarray
) -> None:
    labels = np.array(labels, dtype=int)
    predictions = np.array(predictions, dtype=int)
    
    tp = np.sum((labels == 1) & (predictions == 1))
    fp = np.sum((labels == 0) & (predictions == 1))
    fn = np.sum((labels == 1) & (predictions == 0))
    tn = np.sum((labels == 0) & (predictions == 0))
    
    logger.info(f"混淆矩阵 - TP: {tp}, FP: {fp}, FN: {fn}, TN: {tn}")
