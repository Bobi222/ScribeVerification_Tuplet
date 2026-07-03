import os
import torch
import argparse
from tqdm import tqdm
import yaml

# Import your model and tuplet loss
from src.models.resnet18_tuplet import SiameseNet
from src.losses import TotalLoss

# Import the dataloader function
from src.dataset_tuplets import get_data_loader

def load_config(path="configs/default.yaml"):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def main(config_path):
    cfg = load_config(config_path)
    
    # 1. Grab the names from your config
    model_name = cfg["model"].get("backbone", "custom_model").lower()
    dataset_name = cfg["data"]["dataset_name"].lower()

    # 2. Build a dynamic folder path (e.g., ./checkpoints/resnet34_tsinghua_tuplet)
    base_save_dir = cfg["train"]["save_dir"]
    dynamic_save_dir = os.path.join(base_save_dir, f"{model_name}_{dataset_name}_tuplet")

    # 3. Override the config value in memory so the rest of the script uses it
    cfg["train"]["save_dir"] = dynamic_save_dir

    # Reproducibility
    torch.manual_seed(cfg["seed"])

    # Device setup
    device = "cuda" if torch.cuda.is_available() and cfg["eval"]["device"] == "cuda" else "cpu"
    print(f"Using device: {device}")

    # 1. Load Training Data
    dataset_name = cfg["data"]["dataset_name"]
    batch_size = cfg["train"]["batch_size"]

    print(f"Loading {dataset_name} dataset for training...")
    train_loader = get_data_loader(used_mode='train', dataset_name=dataset_name, batch_size=batch_size, grayflip=cfg["data"]["make_gray_flip_for_minority"])

    # 2. Initialize Model
    model = SiameseNet(
        embedding_dim=cfg["model"]["embedding_dim"],
        pretrained=cfg["model"]["pretrained"],
    ).to(device)

    # 3. Optimizer
    if cfg["train"]["optimizer"].lower() == "adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=cfg["train"]["lr"],
            weight_decay=cfg["train"]["weight_decay"],
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg["train"]["lr"],
            momentum=0.9,
            weight_decay=cfg["train"]["weight_decay"],
        )

    os.makedirs(cfg["train"]["save_dir"], exist_ok=True)

    # 4. Initialize Loss
    tuplet_criterion = TotalLoss(weight=cfg["loss"]["weight"], epsilon=cfg["loss"]["epsilon"])

    # 5. Training Loop
    for epoch in range(1, cfg["train"]["epochs"] + 1):

        # --- TRAINING (11 images per step) ---
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{cfg['train']['epochs']}")

        for anc, p1, p2, p3, p4, p5, n1, n2, n3, n4, n5, _ in pbar:

            # Move everything to the GPU/CPU
            anc = anc.to(device)
            p1, p2, p3, p4, p5 = p1.to(device), p2.to(device), p3.to(device), p4.to(device), p5.to(device)
            n1, n2, n3, n4, n5 = n1.to(device), n2.to(device), n3.to(device), n4.to(device), n5.to(device)

            optimizer.zero_grad()

            # Process each image individually through the model
            anc_out = model(anc)
            p1_out, p2_out, p3_out, p4_out, p5_out = model(p1), model(p2), model(p3), model(p4), model(p5)
            n1_out, n2_out, n3_out, n4_out, n5_out = model(n1), model(n2), model(n3), model(n4), model(n5)

            # Calculate the tuplet loss
            loss = tuplet_criterion(anc_out, p1_out, p2_out, p3_out, p4_out, p5_out,
                                    n1_out, n2_out, n3_out, n4_out, n5_out)

            loss.backward()

            # VGG19 solution?
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            running_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        avg_train_loss = running_loss / len(train_loader)
        print(f"Epoch {epoch} Training loss: {avg_train_loss:.4f}")

        # --- CHECKPOINT SAVING ---
        ckpt_filename = f"{model_name}_{dataset_name}_tuplet_e{epoch:02d}.pt"
        ckpt_epoch = os.path.join(cfg["train"]["save_dir"], ckpt_filename)
        
        torch.save(model.state_dict(), ckpt_epoch)
        print(f"Saved checkpoint: {ckpt_filename}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/default.yaml",
                        help="Path to YAML config file")
    args = parser.parse_args()
    main(args.config)
