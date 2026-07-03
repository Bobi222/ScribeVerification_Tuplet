import numpy as np
from sklearn.metrics import roc_curve, roc_auc_score

from sklearn.metrics import roc_curve, roc_auc_score

def roc_stats_from_dist(distances, labels, fixed_dist_thr=None):
    """
    distances: np.array shape [N] (μικρότερη απόσταση => πιο πιθανό same)
    labels:    np.array shape [N] με {0,1}
    fixed_dist_thr: float or None
        - None  => βρίσκει best threshold (όπως πριν, ΜΗ σωστό για test)
        - float => χρησιμοποιεί αυτό το threshold (σωστό για deployment / fair eval)
    """

    # ROC χρειάζεται similarity scores (higher => more likely same)
    scores = -distances
    fpr, tpr, thr = roc_curve(labels, scores)
    auc = roc_auc_score(labels, scores)

    def confusion_at_dist_thr(dthr):
        preds = (distances <= dthr).astype(int)
        tp = ((preds == 1) & (labels == 1)).sum()
        tn = ((preds == 0) & (labels == 0)).sum()
        fp = ((preds == 1) & (labels == 0)).sum()
        fn = ((preds == 0) & (labels == 1)).sum()

        FRR = fn / max(1, (fn + tp))  # False Rejection Rate
        FAR = fp / max(1, (fp + tn))  # False Acceptance Rate
        ACC = (tp + tn) / max(1, (tp + tn + fp + fn))
        return tp, tn, fp, fn, FRR, FAR, ACC

    # --- Case A: Fixed threshold (το σωστό για την περίπτωση σου) ---
    if fixed_dist_thr is not None:
        tp, tn, fp, fn, FRR, FAR, ACC = confusion_at_dist_thr(float(fixed_dist_thr))

        return {
            "fpr": fpr,
            "tpr": tpr,
            "thr": thr,
            "auc": float(auc),

            # fixed operating point
            "fixed_dist_thr": float(fixed_dist_thr),
            "FRR": float(FRR),
            "FAR": float(FAR),
            "ACC": float(ACC),
            "TP": int(tp),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
        }

    # --- Case B: Find best threshold (όπως πριν) ---
    best_acc, best_thr, best_dthr = -1.0, None, None
    for sthr in thr:
        dthr = -sthr
        tp, tn, fp, fn, FRR, FAR, ACC = confusion_at_dist_thr(dthr)
        if ACC > best_acc:
            best_acc, best_thr, best_dthr = ACC, sthr, dthr

    tp, tn, fp, fn, FRR, FAR, ACC = confusion_at_dist_thr(best_dthr)

    return {
        "fpr": fpr,
        "tpr": tpr,
        "thr": thr,
        "auc": float(auc),

        "best_score_thr": float(best_thr),
        "best_dist_thr": float(best_dthr),
        "FRR": float(FRR),
        "FAR": float(FAR),
        "ACC": float(ACC),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
    }

