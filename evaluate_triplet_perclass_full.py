# evaluate_triplet_perclass_full.py
# Triplet evaluation on fixed pairs + per-class metrics + (distance) split conformal uncertainty
import os
import csv
import argparse
import importlib
from pathlib import Path
from collections import defaultdict

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC"]
plt.rcParams["axes.unicode_minus"] = False

from src.transforms import get_eval_transform
from src.dataset_pairs import PairDataset
from src.metrics import roc_stats_from_dist
from src.viz import plot_roc_triplet

# -----------------------------
# IO helpers
# -----------------------------
#def read_pairs_csv(path):
#    pairs = []
#    with open(path, "r", encoding="utf-8") as f:
       # r = csv.DictReader(f)
      #  for row in r:
     #       pairs.append((row["path1"], row["path2"], int(row["label"])))
    #return pairs
def read_pairs_csv(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            # pairs.append((row["path1"], row["path2"], int(row["label"])))
            path1 = row["path1"].replace('\\', '/')
            path2 = row["path2"].replace('\\', '/')
            # pairs.append((row["path1"], row["path2"], int(row["label"])))
            pairs.append((path1,path2,int(row["label"])))
    return pairs


def infer_class_from_path(p):
    # expects .../<class_name>/<file>
    return os.path.basename(os.path.dirname(p))


# -----------------------------
# Model helpers (Triplet or Siamese-compatible)
# -----------------------------
def load_model(model_module: str, embedding_dim: int, pretrained: bool, device: str):
    """
    Triplet module example:
      "src.models.mobilenetv3_plus_exact_triplet"
      "src.models.vit_triplet"
    Must expose:
      - TripletNet (preferred) or SiameseNet
      - pairwise_l2(z1,z2)
    """
    m = importlib.import_module(model_module)

    if hasattr(m, "TripletNet"):
        Net = getattr(m, "TripletNet")
    elif hasattr(m, "SiameseNet"):
        Net = getattr(m, "SiameseNet")
    else:
        raise RuntimeError(f"{model_module} must define TripletNet or SiameseNet")

    if not hasattr(m, "pairwise_l2"):
        raise RuntimeError(f"{model_module} must define pairwise_l2(z1,z2)")

    pairwise_l2 = getattr(m, "pairwise_l2")
    model = Net(embedding_dim=embedding_dim, pretrained=pretrained).to(device)
    return model, pairwise_l2


def forward_pair_embeddings(model, x1, x2):
    """
    Make triplet models evaluable on (x1,x2) pairs by trying common forward APIs:
      - forward_pair(x1,x2) -> (z1,z2)
      - forward_once(x) -> z
      - forward(x1,x2) -> (z1,z2)
    """
    if hasattr(model, "forward_pair"):
        return model.forward_pair(x1, x2)

    if hasattr(model, "forward_once"):
        return model.forward_once(x1), model.forward_once(x2)

    out = model(x1, x2)
    if isinstance(out, (tuple, list)) and len(out) == 2:
        return out[0], out[1]

    raise RuntimeError("Triplet model does not support pair evaluation (need forward_pair/forward_once/forward(x1,x2)->(z1,z2)).")


def run_pairs_forward(model, pairwise_l2, dl, device):
    all_dist = []
    all_label = []
    all_p1 = []
    all_p2 = []

    with torch.no_grad():
        for x1, x2, y, p1, p2 in tqdm(dl, desc="Forward"):
            x1, x2 = x1.to(device), x2.to(device)
            z1, z2 = forward_pair_embeddings(model, x1, x2)
            dist = pairwise_l2(z1, z2).detach().cpu().numpy()

            all_dist.append(dist)
            all_label.append(np.array(y))
            all_p1.extend(list(p1))
            all_p2.extend(list(p2))

    distances = np.concatenate(all_dist).astype(np.float32)
    labels = np.concatenate(all_label).astype(np.int32)
    return distances, labels, all_p1, all_p2


# -----------------------------
# Plots / visualization
# -----------------------------
def _annotate_heatmap(ax, mat, fontsize=7):
    n = mat.shape[0]
    for i in range(n):
        for j in range(n):
            v = int(mat[i, j])
            if v != 0:
                ax.text(j, i, str(v), ha="center", va="center", fontsize=fontsize)


def save_confusion_heatmap(mat, classes, title, out_path, xlabel, ylabel, figsize=(10, 10)):
    plt.figure(figsize=figsize)
    ax = plt.gca()
    im = ax.imshow(mat, aspect="auto")
    plt.colorbar(im, fraction=0.046, pad=0.04)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=60, ha="right")
    ax.set_yticklabels(classes)

    _annotate_heatmap(ax, mat)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_bar(values_by_class, title, out_path, ylabel, figsize=(12, 4)):
    classes = list(values_by_class.keys())
    vals = [values_by_class[c] for c in classes]
    plt.figure(figsize=figsize)
    plt.bar(classes, vals)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.xticks(rotation=60, ha="right")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_cm_k_vs_rest(tp, fp, fn, tn, title, out_path):
    fig, ax = plt.subplots(figsize=(7, 4.8))

    W_small = 1.5
    W_big = 3.0
    H_small = 1.5
    H_big = 3.0

    x0 = 0.0
    x1 = x0 + W_small
    x2 = x1 + W_big

    y0 = 0.0
    y1 = y0 + H_big
    y2 = y1 + H_small

    col_tp = "#8bd17c"
    col_fn = "#d9826f"
    col_fp = "#d9826f"
    col_tn = "#f2b37c"

    def block(x, y, w, h, label, value, color):
        ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="black", linewidth=1.5))
        ax.text(x + w / 2, y + h / 2, f"{label}\n{int(value)}", ha="center", va="center", fontsize=15)

    block(x0, y1, W_small, H_small, "TP", tp, col_tp)
    block(x1, y1, W_big, H_small, "FN", fn, col_fn)
    block(x0, y0, W_small, H_big, "FP", fp, col_fp)
    block(x1, y0, W_big, H_big, "TN", tn, col_tn)

    fig.suptitle(title, fontsize=20, y=0.97)
    ax.set_title("Estimate", fontsize=14, pad=14)
    ax.set_ylabel("Ground truth", fontsize=14, labelpad=20)

    ax.set_xlim(0, x2)
    ax.set_ylim(0, y2)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_aspect("equal")

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def save_distance_hist(distances, labels, out_path):
    plt.figure(figsize=(10, 4))
    pos = distances[labels == 1]
    neg = distances[labels == 0]
    plt.hist(pos, bins=60, alpha=0.6, label="same (y=1)")
    plt.hist(neg, bins=60, alpha=0.6, label="diff (y=0)")
    plt.title("Distance distributions (test)")
    plt.xlabel("distance")
    plt.ylabel("count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -----------------------------
# Uncertainty: Split Conformal on distance (SAME LOGIC AS SIAMESE SCRIPT)
# -----------------------------
def conformal_quantile(values: np.ndarray, q: float) -> float:
    """
    Conformal-style quantile using order statistic:
      k = ceil((n+1)*q), return sorted[k-1]
    """
    v = np.sort(np.asarray(values, dtype=np.float32))
    n = len(v)
    if n == 0:
        raise RuntimeError("Empty calibration values.")
    k = int(np.ceil((n + 1) * q))
    k = min(max(k, 1), n)
    return float(v[k - 1])


def build_distance_thresholds(d_calib: np.ndarray, y_calib: np.ndarray, alpha: float):
    """
    Label-conditional split conformal thresholds (distance-only, no probabilities).

    We split alpha into two tails (alpha/2 each):
      SAME is included if d <= q_same, where q_same = quantile(d|y=1, 1 - alpha/2)
      DIFF is included if d >= q_diff, where q_diff = quantile(d|y=0, alpha/2)

    This yields:
      - {same} for small distances
      - {diff} for large distances
      - {} for the gap when q_same < q_diff  (abstain region)
      - {same,diff} for the overlap when q_same >= q_diff (ambiguous region)
    """
    d_calib = np.asarray(d_calib, dtype=np.float32)
    y_calib = np.asarray(y_calib, dtype=np.int32)

    d_same = d_calib[y_calib == 1]
    d_diff = d_calib[y_calib == 0]

    if len(d_same) < 10 or len(d_diff) < 10:
        raise RuntimeError(f"Not enough calibration pairs: same={len(d_same)}, diff={len(d_diff)}")

    q_same = conformal_quantile(d_same, 1.0 - alpha / 2.0)
    q_diff = conformal_quantile(d_diff, alpha / 2.0)
    return q_same, q_diff


def prediction_set_from_thresholds(d: float, q_same: float, q_diff: float):
    S = set()
    if d <= q_same:
        S.add("same")
    if d >= q_diff:
        S.add("diff")
    return S


def compute_uncertainty_report_distance(distances, labels, q_same, q_diff):
    distances = np.asarray(distances, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)

    n = len(distances)

    true_in_set = 0
    singleton = 0
    ambiguous = 0
    empty = 0

    confident_correct = 0
    confident_total = 0

    sets = []

    same_total = int(np.sum(labels == 1))
    diff_total = int(np.sum(labels == 0))
    same_covered = 0
    diff_covered = 0

    for d, y in zip(distances, labels):
        S = prediction_set_from_thresholds(float(d), q_same, q_diff)
        sets.append(S)

        true_label = "same" if int(y) == 1 else "diff"
        if true_label in S:
            true_in_set += 1
            if int(y) == 1:
                same_covered += 1
            else:
                diff_covered += 1

        if len(S) == 1:
            singleton += 1
            confident_total += 1
            pred = next(iter(S))
            if pred == true_label:
                confident_correct += 1
        elif len(S) == 2:
            ambiguous += 1
        else:
            empty += 1

    report = {
        "coverage": true_in_set / max(n, 1),
        "coverage_same": (same_covered / same_total) if same_total > 0 else float("nan"),
        "coverage_diff": (diff_covered / diff_total) if diff_total > 0 else float("nan"),
        "singleton_rate": singleton / max(n, 1),
        "ambiguous_rate": ambiguous / max(n, 1),
        "empty_rate": empty / max(n, 1),
        "selective_acc": (confident_correct / confident_total) if confident_total > 0 else float("nan"),
        "confident_total": confident_total,
        "n": n,
    }
    return report, sets


def save_dist_hist_conformal(distances, labels, q_same, q_diff, out_path):
    plt.figure(figsize=(10, 4))
    pos = distances[labels == 1]
    neg = distances[labels == 0]
    plt.hist(pos, bins=60, alpha=0.6, label="same (y=1)")
    plt.hist(neg, bins=60, alpha=0.6, label="diff (y=0)")
    plt.axvline(q_same, linestyle="--", linewidth=2, label=f"q_same={q_same:.4f}")
    plt.axvline(q_diff, linestyle="--", linewidth=2, label=f"q_diff={q_diff:.4f}")
    plt.title("Distance distributions + conformal thresholds")
    plt.xlabel("distance")
    plt.ylabel("count")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


# -----------------------------
# Main
# -----------------------------
def main(args):
    device = "cuda" if (args.device == "cuda" and torch.cuda.is_available()) else "cpu"
    print("Using device:", device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "roc_per_class").mkdir(exist_ok=True)
    (out_dir / "plots").mkdir(exist_ok=True)
    (out_dir / "uncertainty").mkdir(exist_ok=True)

    # 1) Load eval pairs + dataset
    fixed_pairs = read_pairs_csv(args.pairs_csv)
    transform = get_eval_transform(img_size=args.img_size)

    ds = PairDataset(root=args.data_root, transform=transform, for_eval=True, fixed_pairs=fixed_pairs)
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    # 2) Load model + checkpoint
    model, pairwise_l2 = load_model(args.model_module, args.embedding_dim, args.pretrained, device)

    ckpt_path = args.ckpt
    if ckpt_path is None:
        ckpts = sorted([p for p in os.listdir(args.checkpoints_dir) if p.endswith(".pt")])
        assert ckpts, f"No checkpoints found in {args.checkpoints_dir}"
        ckpt_path = os.path.join(args.checkpoints_dir, ckpts[-1])

    print("Evaluating checkpoint:", ckpt_path)

    if "weights_only" in torch.load.__code__.co_varnames:
        state = torch.load(ckpt_path, map_location=device, weights_only=True)
    else:
        state = torch.load(ckpt_path, map_location=device)

    model.load_state_dict(state)
    model.eval()

    # 3) Forward on eval pairs
    distances, labels, all_p1, all_p2 = run_pairs_forward(model, pairwise_l2, dl, device)

    # =========================================================
    # 3.5) SAVE yuce.txt and biaoqian.txt FOR EXTERNAL PLOTTING
    # =========================================================
    # We construct a filename prefix based on the model module or output dir
    # e.g., "X_vgg19_yuce.txt"
    model_name = args.model_module.split('.')[-1]  # e.g., 'vgg19_siamese'
    
    yuce_path = out_dir / f"X_{model_name}_yuce.txt"
    biaoqian_path = out_dir / f"X_{model_name}_biaoqian.txt"

    print(f"\n--- Saving raw outputs for ROC plotting ---")
    # Save distances (yuce).  L2 distances. 
    # 0 = perfect match, higher = different.
    np.savetxt(str(yuce_path), distances, fmt='%.6f')
    
    # Save labels (biaoqian). 0 = Different, 1 = Same
    np.savetxt(str(biaoqian_path), labels, fmt='%d', delimiter=' ')
    
    print(f"Saved distances to: {yuce_path}")
    print(f"Saved labels to:    {biaoqian_path}")

    # 4) Overall metrics + ROC
    stats = roc_stats_from_dist(distances, labels)
    thr = float(stats["best_dist_thr"])

    print("\n--- Overall Evaluation Results (Triplet model on pairs) ---")
    print(f"AUC   : {stats['auc']:.4f}")
    print(f"ACC   : {stats['ACC']:.4f} (at best threshold)")
    print(f"FAR   : {stats['FAR']:.4f}")
    print(f"FRR   : {stats['FRR']:.4f}")
    print(f"Best distance threshold: {thr:.6f}\n")

    print("--- Overall Confusion Counts ---")
    print(f"TP: {stats['TP']} | TN: {stats['TN']} | FP: {stats['FP']} | FN: {stats['FN']}")

    roc_path = out_dir / "roc_overall.png"
    plot_roc_triplet(stats["fpr"], stats["tpr"], stats["auc"], out_path=str(roc_path))
    print("Saved overall ROC:", roc_path)

    # Save test distance histogram
    dist_hist = out_dir / "uncertainty" / "dist_hist_test.png"
    save_distance_hist(distances, labels, str(dist_hist))
    print("Saved test distance histogram:", dist_hist)

    # 4b) Uncertainty via distance conformal (same behaviour as siamese script)
    if args.calib_pairs_csv is None or args.calib_root is None:
        print("\n[Uncertainty] Skipped (no --calib_root / --calib_pairs_csv).")
    else:
        print("\n[Uncertainty] Running split conformal on distances (no probabilities) ...")

        calib_pairs = read_pairs_csv(args.calib_pairs_csv)
        calib_ds = PairDataset(root=args.calib_root, transform=transform, for_eval=True, fixed_pairs=calib_pairs)
        calib_dl = DataLoader(calib_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

        d_calib, y_calib, _, _ = run_pairs_forward(model, pairwise_l2, calib_dl, device)

        q_same, q_diff = build_distance_thresholds(d_calib, y_calib, alpha=args.epsilon)

        print(f"[Uncertainty] q_same (same accept) : {q_same:.6f}")
        print(f"[Uncertainty] q_diff (diff accept) : {q_diff:.6f}")
        if q_same < q_diff:
            print("[Uncertainty] Gap region -> abstain/empty sets expected.")
        else:
            print("[Uncertainty] Overlap region -> ambiguous sets may appear.")

        unc_report, pred_sets = compute_uncertainty_report_distance(distances, labels, q_same, q_diff)

        print("\n--- Uncertainty Report (Distance Conformal Sets) ---")
        print(f"Coverage        : {unc_report['coverage']:.4f}")
        print(f"Coverage SAME   : {unc_report['coverage_same']:.4f}")
        print(f"Coverage DIFF   : {unc_report['coverage_diff']:.4f}")
        print(f"Singleton rate  : {unc_report['singleton_rate']:.4f}")
        print(f"Ambiguous rate  : {unc_report['ambiguous_rate']:.4f}")
        print(f"Empty rate      : {unc_report['empty_rate']:.4f} (abstain)")
        print(f"Selective ACC   : {unc_report['selective_acc']:.4f} (only singleton predictions)")
        print(f"Confident pairs : {unc_report['confident_total']} / {unc_report['n']}")

        # Save plot with thresholds
        out_plot = out_dir / "uncertainty" / "dist_hist_conformal.png"
        save_dist_hist_conformal(distances, labels, q_same, q_diff, str(out_plot))
        print("[Uncertainty] Saved:", out_plot)

        # Save per-pair CSV
        out_csv = out_dir / "uncertainty" / "per_pair_prediction_sets.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["path1", "path2", "label", "distance", "pred_set"])
            for p1_, p2_, y_, d_, S in zip(all_p1, all_p2, labels, distances, pred_sets):
                tag = "{" + ",".join(sorted(list(S))) + "}"
                w.writerow([p1_, p2_, int(y_), float(d_), tag])
        print("[Uncertainty] Saved per-pair sets:", out_csv)

    # 5) Build per-class pair-conditioned indices
    per_class_indices = defaultdict(list)
    for i, (p1, p2, y) in enumerate(zip(all_p1, all_p2, labels)):
        c1 = infer_class_from_path(p1)
        c2 = infer_class_from_path(p2)
        if y == 1:
            per_class_indices[c1].append(i)
        else:
            per_class_indices[c1].append(i)
            per_class_indices[c2].append(i)

    print("\n--- Per-class Results (pair-conditioned) ---")
    cm_k_vs_rest_dir = out_dir / "plots" / "cm_k_vs_rest_per_class"
    cm_k_vs_rest_dir.mkdir(parents=True, exist_ok=True)

    per_class_rows = []
    per_class_stats = {}

    for cls, idxs in sorted(per_class_indices.items()):
        if len(idxs) < args.min_pairs_per_class:
            continue

        d_cls = distances[idxs]
        y_cls = labels[idxs]
        st = roc_stats_from_dist(d_cls, y_cls)
        per_class_stats[cls] = st

        print(f"\nClass: {cls} (pairs={len(idxs)})")
        print(f"  AUC : {st['auc']:.4f}")
        print(f"  ACC : {st['ACC']:.4f}")
        print(f"  FAR : {st['FAR']:.4f}")
        print(f"  FRR : {st['FRR']:.4f}")

        roc_cls_path = out_dir / "roc_per_class" / f"roc_{cls.replace(' ', '_')}.png"
        plot_roc_triplet(st["fpr"], st["tpr"], st["auc"], out_path=str(roc_cls_path))

        cm_out = cm_k_vs_rest_dir / f"cm_k_vs_rest_{cls.replace(' ', '_')}.png"
        save_cm_k_vs_rest(st["TP"], st["FP"], st["FN"], st["TN"],
                          f"Confusion Matrix (k vs rest) — {cls}", str(cm_out))

        per_class_rows.append({
            "class": cls, "pairs": len(idxs),
            "auc": st["auc"], "acc": st["ACC"], "far": st["FAR"], "frr": st["FRR"],
            "tp": st["TP"], "tn": st["TN"], "fp": st["FP"], "fn": st["FN"],
        })

    csv_out = out_dir / "per_class_metrics.csv"
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(per_class_rows[0].keys()) if per_class_rows else
                           ["class", "pairs", "auc", "acc", "far", "frr", "tp", "tn", "fp", "fn"])
        w.writeheader()
        for row in per_class_rows:
            w.writerow(row)
    print("\nSaved per-class CSV:", csv_out)

    # 6) Global confusion matrices
    class_names = sorted({infer_class_from_path(p) for p in all_p1 + all_p2})
    c2i = {c: i for i, c in enumerate(class_names)}
    n = len(class_names)

    false_accept_cm = np.zeros((n, n), dtype=np.int32)
    false_reject_cm = np.zeros((n, n), dtype=np.int32)

    for p1, p2, y, d in zip(all_p1, all_p2, labels, distances):
        c1 = infer_class_from_path(p1)
        c2 = infer_class_from_path(p2)
        pred_same = (d <= thr)

        if y == 0 and pred_same:
            false_accept_cm[c2i[c1], c2i[c2]] += 1

        if y == 1 and (not pred_same):
            false_reject_cm[c2i[c1], c2i[c1]] += 1

    fa_path = out_dir / "plots" / "cm_false_accepts.png"
    fr_path = out_dir / "plots" / "cm_false_rejects.png"

    save_confusion_heatmap(false_accept_cm, class_names,
                           "False-Accept Confusion Matrix (Triplet model, Pred SAME on Different Writers)",
                           str(fa_path), "Impostor class (path2)", "Anchor class (path1)")

    save_confusion_heatmap(false_reject_cm, class_names,
                           "False-Reject Matrix (Triplet model) — Diagonal shows FN count",
                           str(fr_path), "Class", "Class")

    print("\nSaved confusion matrices:")
    print(" ", fa_path)
    print(" ", fr_path)

    # 7) Bar plots
    if per_class_stats:
        auc_by_c = {c: per_class_stats[c]["auc"] for c in class_names if c in per_class_stats}
        acc_by_c = {c: per_class_stats[c]["ACC"] for c in class_names if c in per_class_stats}
        far_by_c = {c: per_class_stats[c]["FAR"] for c in class_names if c in per_class_stats}
        frr_by_c = {c: per_class_stats[c]["FRR"] for c in class_names if c in per_class_stats}

        save_bar(auc_by_c, "Per-class AUC (pair-conditioned)", str(out_dir / "plots" / "bar_auc_per_class.png"), "AUC")
        save_bar(acc_by_c, "Per-class ACC (pair-conditioned)", str(out_dir / "plots" / "bar_acc_per_class.png"), "ACC")
        save_bar(far_by_c, "Per-class FAR (pair-conditioned)", str(out_dir / "plots" / "bar_far_per_class.png"), "FAR")
        save_bar(frr_by_c, "Per-class FRR (pair-conditioned)", str(out_dir / "plots" / "bar_frr_per_class.png"), "FRR")
        print("\nSaved bar plots in:", out_dir / "plots")

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # Data
    parser.add_argument("--data_root", type=str, default="./data/test")
    parser.add_argument("--pairs_csv", type=str, default="./data/test_pairs.csv")
    parser.add_argument("--img_size", type=int, default=224)

    # Loader
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--num_workers", type=int, default=2)

    # Model
    parser.add_argument("--model_module", type=str, required=True)
    parser.add_argument("--embedding_dim", type=int, default=10)
    parser.add_argument("--pretrained", action="store_true")

    # Checkpoint
    parser.add_argument("--checkpoints_dir", type=str, default="./checkpoints")
    parser.add_argument("--ckpt", type=str, default=None)

    # Eval controls
    parser.add_argument("--min_pairs_per_class", type=int, default=200)
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"])

    # Conformal (distance)
    parser.add_argument("--calib_root", type=str, default=None)
    parser.add_argument("--calib_pairs_csv", type=str, default=None)
    parser.add_argument("--epsilon", type=float, default=0.05,
                        help="Alpha (miscoverage). Internally split to alpha/2 per tail.")

    # Output
    parser.add_argument("--out_dir", type=str, default="./eval_outputs_triplet")

    args = parser.parse_args()
    main(args)
