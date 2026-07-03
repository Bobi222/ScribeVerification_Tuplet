import os, csv, torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
import matplotlib.pyplot as plt

from src.transforms import get_eval_transform
from src.dataset_pairs import PairDataset
from models.mobilenetv3_siamese import SiameseNet, pairwise_l2
from src.metrics import roc_stats_from_dist
from src.viz import plot_roc


def read_pairs_csv(path):
    pairs = []
    with open(path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            pairs.append((row["path1"], row["path2"], int(row["label"])))
    return pairs


def infer_class_from_path(p):
    # expects .../<class_name>/<file>
    return os.path.basename(os.path.dirname(p))


def save_heatmap(C, classes, out_path, title, annotate_limit=25):
    """
    Save an NxN heatmap.
    """
    fig_w = max(10, 0.35 * len(classes) + 6)
    fig_h = max(10, 0.35 * len(classes) + 6)

    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(C)

    ax.set_xticks(np.arange(len(classes)))
    ax.set_yticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=90)
    ax.set_yticklabels(classes)

    ax.set_xlabel("Other class (path2)")
    ax.set_ylabel("Anchor class (path1)")
    ax.set_title(title)

    if len(classes) <= annotate_limit:
        for (i, j), v in np.ndenumerate(C):
            if v > 0:
                ax.text(j, i, str(int(v)), ha="center", va="center", fontsize=8)

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def save_bar(values, classes, out_path, title, xlabel="Class", ylabel="Count"):
    """
    Save a bar chart with class names on x-axis.
    """
    fig_w = max(12, 0.25 * len(classes) + 6)
    fig, ax = plt.subplots(figsize=(fig_w, 5))
    ax.bar(np.arange(len(classes)), values)

    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_xticks(np.arange(len(classes)))
    ax.set_xticklabels(classes, rotation=90)

    plt.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    # 1. Load test pairs
    fixed_pairs = read_pairs_csv("data/test_pairs.csv")
    transform = get_eval_transform(img_size=224)

    ds = PairDataset(
        root="./data/test",
        transform=transform,
        for_eval=True,
        fixed_pairs=fixed_pairs
    )
    dl = DataLoader(ds, batch_size=128, shuffle=False, num_workers=2)

    # 2. Load latest checkpoint
    ckpts = sorted([p for p in os.listdir("checkpoints") if p.endswith(".pt")])
    assert ckpts, "❌ No checkpoints found in ./checkpoints/"
    ckpt_path = os.path.join("checkpoints", ckpts[-1])
    print("Evaluating checkpoint:", ckpt_path)

    # 3. Load model
    model = SiameseNet(embedding_dim=10, pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    # 4. Compute distances + keep paths
    all_dist, all_label, all_p1, all_p2 = [], [], [], []

    with torch.no_grad():
        for x1, x2, y, p1, p2 in tqdm(dl, desc="Eval"):
            x1, x2 = x1.to(device), x2.to(device)
            z1, z2 = model(x1, x2)
            dist = pairwise_l2(z1, z2).detach().cpu().numpy()

            all_dist.append(dist)
            all_label.append(np.array(y))
            all_p1.extend(list(p1))
            all_p2.extend(list(p2))

    distances = np.concatenate(all_dist).astype(np.float32)
    labels = np.concatenate(all_label).astype(np.int32)

    # ---- Overall metrics (binary verification)
    stats = roc_stats_from_dist(distances, labels)

    print("\n--- Overall Evaluation Results ---")
    print(f"AUC   : {stats['auc']:.4f}")
    print(f"ACC   : {stats['ACC']:.4f} (at best threshold)")
    print(f"FAR   : {stats['FAR']:.4f}")
    print(f"FRR   : {stats['FRR']:.4f}")
    print(f"Best distance threshold: {stats['best_dist_thr']:.4f}\n")

    print("--- Overall Confusion Matrix ---")
    print(f"TP: {stats['TP']} | TN: {stats['TN']} | FP: {stats['FP']} | FN: {stats['FN']}")

    # Save overall ROC
    plot_roc(stats["fpr"], stats["tpr"], stats["auc"], out_path="roc.png")
    print("Saved: roc.png")

    # ---------------------------------------------------------
    # Build:
    #  (A) False-accept confusion matrix (NxN): only negatives predicted SAME
    #  (B) False rejects per class (bar): positives predicted DIFFERENT (FN per class)
    #  (C) False accepts per class (bar): negatives predicted SAME (FP involvement per class)
    # ---------------------------------------------------------
    thr = float(stats["best_dist_thr"])

    classes = sorted(
        set(infer_class_from_path(p) for p in all_p1) |
        set(infer_class_from_path(p) for p in all_p2)
    )
    cls_to_i = {c: i for i, c in enumerate(classes)}
    N = len(classes)

    # (A) NxN false-accept matrix
    C_fa = np.zeros((N, N), dtype=np.int64)

    # (B) FN per class (false rejects for genuine pairs)
    fn_per_class = np.zeros(N, dtype=np.int64)

    # (C) FP per class (false accepts for impostor pairs) - count by anchor class
    fp_per_class = np.zeros(N, dtype=np.int64)

    # Optional: how many genuine pairs each class had (for normalization later if you want)
    pos_count_per_class = np.zeros(N, dtype=np.int64)

    for p1, p2, y, d in zip(all_p1, all_p2, labels, distances):
        c1 = infer_class_from_path(p1)  # anchor
        c2 = infer_class_from_path(p2)  # other

        i = cls_to_i[c1]
        j = cls_to_i[c2]

        pred_same = (d < thr)

        if y == 1:
            # genuine pair for class c1
            pos_count_per_class[i] += 1
            if not pred_same:
                # false reject
                fn_per_class[i] += 1
        else:
            if pred_same:
                # false accept: confusion from anchor c1 to other c2
                C_fa[i, j] += 1
                fp_per_class[i] += 1

    # Force diagonal to 0 for the false-accept matrix (cleaner visualization)
    np.fill_diagonal(C_fa, 0)

    # Save (A)
    save_heatmap(
        C_fa, classes,
        out_path="cm_false_accepts.png",
        title="False-Accept Confusion Matrix (Pred SAME on Different Writers)"
    )
    print("Saved: cm_false_accepts.png")

    # Save (B)
    save_bar(
        fn_per_class, classes,
        out_path="false_rejects_per_class.png",
        title="False Rejects per Class (Genuine pairs predicted DIFFERENT)",
        ylabel="False Reject Count"
    )
    print("Saved: false_rejects_per_class.png")

    # Save (C)
    save_bar(
        fp_per_class, classes,
        out_path="false_accepts_per_class.png",
        title="False Accepts per Anchor Class (Impostor pairs predicted SAME)",
        ylabel="False Accept Count"
    )
    print("Saved: false_accepts_per_class.png")


if __name__ == "__main__":
    main()
