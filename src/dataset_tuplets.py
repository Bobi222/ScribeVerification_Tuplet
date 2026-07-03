import os
import random
import glob
import pandas as pd
import numpy as np
from pathlib import Path
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from src.transforms import get_train_transform, get_eval_transform

class FolderTupletDataset(Dataset):
    """Crawls your train folder to generate 11-image tuplets on the fly."""
    def __init__(self, root_dir, transform=None, grayflip_for_minority=True, num_samples=20000):
        self.root = Path(root_dir)
        self.transform = transform
        self.grayflip_for_minority = grayflip_for_minority
        self.num_samples = num_samples
        
        # Load all class folders using the robust glob method
        self.class_to_imgs = {}
        for cls in sorted(os.listdir(self.root)):
            cls_dir = self.root / cls
            if not cls_dir.is_dir():
                continue
            imgs = sorted(sum([glob.glob(str(cls_dir / f"*.{ext}"))
                               for ext in ["png","jpg","jpeg","bmp","tif","tiff"]], []))
            if imgs:
                self.class_to_imgs[cls] = imgs

        self.classes = sorted(self.class_to_imgs.keys())
        self.class_sizes = {c: len(self.class_to_imgs[c]) for c in self.classes}

        # Minority detection
        counts = sorted(self.class_sizes.values())
        if counts:
            median = counts[len(counts)//2]
            self.minority_classes = {c for c,n in self.class_sizes.items() if n < median}
        else:
            self.minority_classes = set()

    def __len__(self):
        return self.num_samples

    def _safe_load(self, path, apply_grayflip=False, max_tries=5):
        cls = Path(path).parent.name
        tries = 0
        while tries < max_tries:
            try:
                img = Image.open(path).convert("RGB")
                if apply_grayflip:
                    img = ImageOps.invert(img.convert("L")).convert("RGB")
                if self.transform:
                    return self.transform(img)
                return img
            except (UnidentifiedImageError, OSError):
                path = random.choice(self.class_to_imgs[cls])
                tries += 1

        arr = np.zeros((224, 224, 3), dtype=np.uint8)
        img = Image.fromarray(arr)
        if self.transform:
            return self.transform(img)
        return img

    def __getitem__(self, idx):
        # Choose anchor class randomly since idx now just tracks num_samples
        anchor_class = random.choice(self.classes)
        class_imgs = self.class_to_imgs[anchor_class]

        # We need 6 images from the anchor class (1 anchor + 5 positives)
        if len(class_imgs) < 6:
            selected_pos = random.choices(class_imgs, k=6)
        else:
            selected_pos = random.sample(class_imgs, 6)

        anchor_path = selected_pos[0]
        pos_paths = selected_pos[1:]

        # Pick 5 negatives from completely random different classes
        other_classes = [c for c in self.classes if c != anchor_class]
        neg_paths = []
        neg_classes = []
        for _ in range(5):
            neg_class = random.choice(other_classes)
            neg_paths.append(random.choice(self.class_to_imgs[neg_class]))
            neg_classes.append(neg_class)

        # Apply the grayflip logic during loading
        is_anchor_minority = self.grayflip_for_minority and (anchor_class in self.minority_classes)
        
        anc = self._safe_load(anchor_path, apply_grayflip=(is_anchor_minority and random.random() < 0.5))
        
        # Load positives with the same probability logic
        positives = [self._safe_load(p, apply_grayflip=(is_anchor_minority and random.random() < 0.5)) for p in pos_paths]
        
        # Load negatives, checking their own minority status
        negatives = [
            self._safe_load(n_path, apply_grayflip=(self.grayflip_for_minority and (n_cls in self.minority_classes) and random.random() < 0.5)) 
            for n_path, n_cls in zip(neg_paths, neg_classes)
        ]

        return (anc, 
                positives[0], positives[1], positives[2], positives[3], positives[4], 
                negatives[0], negatives[1], negatives[2], negatives[3], negatives[4], 
                idx)


class CSVPairDataset(Dataset):
    """Reads your CSV file to get specific pairs for validation/testing."""
    def __init__(self, csv_file, project_root, dataset_name, transform=None):
        self.pairs = pd.read_csv(csv_file) 
        self.project_root = project_root
        self.dataset_name = dataset_name.capitalize() # e.g., 'Tsinghua'
        self.transform = transform

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        row = self.pairs.iloc[idx]
        
        p1 = str(row['path1']).replace('\\', '/')
        p2 = str(row['path2']).replace('\\', '/')
        
        p1 = p1.replace('data/test/', f'data/{self.dataset_name}/test/')
        p2 = p2.replace('data/test/', f'data/{self.dataset_name}/test/')
        
        img1_path = os.path.join(self.project_root, p1)
        img2_path = os.path.join(self.project_root, p2)
        y = float(row['label'])

        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)

        return img1, img2, y

def get_data_loader(used_mode, dataset_name, batch_size, grayflip=True):
    project_root = os.getcwd()
    base_root = os.path.join(project_root, "data", dataset_name.capitalize())

    if used_mode == 'train':
        transform = get_train_transform(img_size=224)
        train_dir = os.path.join(base_root, "train")
        data = FolderTupletDataset(root_dir=train_dir, transform=transform, grayflip_for_minority=grayflip, num_samples=20000)
        is_shuffle = True

    elif used_mode == 'valid':
        transform = get_eval_transform(img_size=224)
        csv_path = os.path.join(base_root, f"test_pairs_{dataset_name.lower()}.csv")
        data = CSVPairDataset(csv_file=csv_path, project_root=project_root, dataset_name=dataset_name, transform=transform)
        is_shuffle = False

    return DataLoader(data, pin_memory=True, batch_size=batch_size, shuffle=is_shuffle)
