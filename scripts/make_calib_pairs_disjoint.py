import csv
import random
from pathlib import Path
import argparse
from collections import defaultdict

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}

def collect_images(root: Path):
    class_to_imgs = {}
    for cls_dir in sorted([d for d in root.iterdir() if d.is_dir()]):
        imgs = [str(p) for p in cls_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS]
        if imgs:
            class_to_imgs[cls_dir.name] = imgs
    return class_to_imgs

def read_used_images_from_pairs(csv_path):
    used = set()
    with open(csv_path, "r", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            used.add(row["path1"])
            used.add(row["path2"])
    return used

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_root", type=str, default="./data/train")
    ap.add_argument("--test_pairs_csv", type=str, default="./data/test_pairs.csv")
    ap.add_argument("--out", type=str, default="./data/calib_pairs_disjoint_balanced.csv")
    ap.add_argument("--n_pos", type=int, default=5000)
    ap.add_argument("--n_neg", type=int, default=5000)
    ap.add_argument("--max_use_per_image", type=int, default=5)
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    random.seed(args.seed)

    train_root = Path(args.train_root)
    out_csv = Path(args.out)

    class_to_imgs = collect_images(train_root)
    used_in_test = read_used_images_from_pairs(args.test_pairs_csv)

    # filter out any image used in test
    for cls in list(class_to_imgs.keys()):
        class_to_imgs[cls] = [img for img in class_to_imgs[cls] if img not in used_in_test]
        if len(class_to_imgs[cls]) == 0:
            del class_to_imgs[cls]

    classes = list(class_to_imgs.keys())
    if len(classes) < 2:
        raise RuntimeError("Not enough classes/images left after excluding test images.")

    # usage cap per image
    use_count = defaultdict(int)

    def can_use(img):
        return use_count[img] < args.max_use_per_image

    def mark_use(img):
        use_count[img] += 1

    # pre-shuffle lists
    for cls in classes:
        random.shuffle(class_to_imgs[cls])

    pairs = []

    # ---- positives ----
    # sample within class
    pos_attempts = 0
    while len([p for p in pairs if p[2] == 1]) < args.n_pos and pos_attempts < args.n_pos * 50:
        pos_attempts += 1
        cls = random.choice(classes)
        imgs = class_to_imgs[cls]
        if len(imgs) < 2:
            continue
        a, b = random.sample(imgs, 2)
        if a == b:
            continue
        if not (can_use(a) and can_use(b)):
            continue
        pairs.append((a, b, 1))
        mark_use(a); mark_use(b)

    n_pos_made = sum(1 for _,_,y in pairs if y == 1)
    if n_pos_made < max(100, int(0.5 * args.n_pos)):
        raise RuntimeError(f"Could not create enough positive pairs (made {n_pos_made}). Increase max_use_per_image or check data.")

    # ---- negatives ----
    neg_attempts = 0
    while len([p for p in pairs if p[2] == 0]) < args.n_neg and neg_attempts < args.n_neg * 80:
        neg_attempts += 1
        c1, c2 = random.sample(classes, 2)
        imgs1 = class_to_imgs[c1]
        imgs2 = class_to_imgs[c2]
        if not imgs1 or not imgs2:
            continue
        a = random.choice(imgs1)
        b = random.choice(imgs2)
        if not (can_use(a) and can_use(b)):
            continue
        pairs.append((a, b, 0))
        mark_use(a); mark_use(b)

    n_neg_made = sum(1 for _,_,y in pairs if y == 0)
    if n_neg_made < max(100, int(0.5 * args.n_neg)):
        raise RuntimeError(f"Could not create enough negative pairs (made {n_neg_made}). Increase max_use_per_image or check data.")

    random.shuffle(pairs)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["path1", "path2", "label"])
        w.writerows(pairs)

    print(f"Saved calibration pairs: {out_csv}")
    print(f"Positives: {n_pos_made} | Negatives: {n_neg_made} | Total: {len(pairs)}")
    print(f"Max use per image: {args.max_use_per_image}")

if __name__ == "__main__":
    main()
