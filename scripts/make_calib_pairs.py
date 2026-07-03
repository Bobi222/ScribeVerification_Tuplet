import csv
import random
from pathlib import Path
import argparse

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def collect(root: Path):
    root = Path(root)
    class_to_imgs = {}
    for cls_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        imgs = sorted([str(p) for p in cls_dir.glob("*") if p.suffix.lower() in IMG_EXTS])
        if imgs:
            class_to_imgs[cls_dir.name] = imgs
    return class_to_imgs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default="./data/train", help="Train root with class subfolders.")
    ap.add_argument("--out", type=str, default="./data/calib_pairs.csv", help="Output CSV.")
    ap.add_argument("--pairs", type=int, default=20000, help="How many pairs to generate (approx).")
    ap.add_argument("--pos_neg_ratio", type=float, default=1.0, help="pos/neg ratio, 1.0 => 50/50 roughly.")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    random.seed(args.seed)

    root = Path(args.root)
    out_csv = Path(args.out)

    class_to_imgs = collect(root)
    classes = list(class_to_imgs.keys())
    if len(classes) < 2:
        raise RuntimeError("Need at least 2 classes in train root.")

    pairs = []
    target_pairs = int(args.pairs)

    # If pos_neg_ratio = r, then pos fraction = r/(r+1), neg fraction = 1/(r+1)
    pos_frac = args.pos_neg_ratio / (args.pos_neg_ratio + 1.0)
    neg_frac = 1.0 - pos_frac

    while len(pairs) < target_pairs:
        if random.random() < pos_frac:
            # positive
            c = random.choice(classes)
            imgs = class_to_imgs[c]
            if len(imgs) < 2:
                continue
            a, b = random.sample(imgs, 2)
            pairs.append((a, b, 1))
        else:
            # negative
            c1, c2 = random.sample(classes, 2)
            a = random.choice(class_to_imgs[c1])
            b = random.choice(class_to_imgs[c2])
            pairs.append((a, b, 0))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path1", "path2", "label"])
        w.writerows(pairs)

    print(f"Saved {len(pairs)} calibration pairs to: {out_csv}")


if __name__ == "__main__":
    main()
