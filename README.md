```markdown
# Scribe Verification via Co-Tuplet Deep Metric Learning

Official repository for the research thesis: **"Scribe Verification in Chinese Manuscripts: From Siamese Baselines to Co-Tuplet Vision Transformers."**

This repository implements a deep metric learning framework for verifying the authorship of historical and modern calligraphy manuscripts. It specifically focuses on optimizing Vision Transformer (ViT) backbones using the **Co-Tuplet loss** to overcome the challenges of stylistic mimicry, physical degradation, and decision ambiguity in paleographic analysis.

## 🎓 Academic Acknowledgments
This research builds upon and extends established methodologies in paleography and deep metric learning. We gratefully acknowledge the following foundational works:

* **Tsinghua Bamboo Slips Methodology:** Based on the framework established by **Wang et al. (2026)** regarding the analysis of the Tsinghua University Bamboo Slips.
* **Co-Tuplet Metric Learning:** The core Co-Tuplet loss formulation and multi-target repulsion mechanism are based on the work of **Huang \& Lu (2023)**.
* **Implementation & Pipeline:** This work is an extension of the scribe verification framework developed by **Liakopoulos et al. (2026)**.

*Full BibTeX citations can be found in the included `CITATIONS.bib` file.*

## 📂 Repository Structure
```text
ScribeVerification_Tuplet/
├── configs/             # Hyperparameter configuration files
├── src/                 # Core logic
│   ├── model.py         # Architecture definitions (ViT/ResNet/MobileNet)
│   ├── loss.py          # Co-Tuplet loss implementation
│   └── utils.py         # Conformal prediction and evaluation metrics
├── train.py             # Entry point for training
├── evaluate.py          # Entry point for verification and conformal calibration
├── requirements.txt     # Environment dependencies
├── CITATIONS.bib        # BibTeX references for academic attribution
└── README.md

```

## 🚀 Training

To train the model, execute the `train.py` script. The training pipeline supports Siamese, Triplet, and Co-Tuplet paradigms.

```bash
python train.py --backbone vit --loss cotuplet --batch_size 32 --epochs 30

```

## 🔍 Evaluation

To evaluate a trained model, use the `evaluate.py` script. This pipeline outputs AUC, Accuracy, FAR, FRR, and calibrates uncertainty via conformal prediction.

```bash
python evaluate.py --model_path checkpoints/best_model.pth --config configs/eval_config.yaml

```

## 📝 Citation

If you use this framework in your research, please cite the primary thesis and the foundational works included in `CITATIONS.bib`.

## ⚖️ License

This project is intended for academic research purposes. Please ensure appropriate attribution when utilizing this framework.

```

```