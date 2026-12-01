# BEM-UNet

Code repository for **BEM-UNet**: a boundary-enhanced medical image segmentation architecture built upon efficient state-space modeling.

The BEM-UNet paper is published in *The Visual Computer* (2026): [https://doi.org/10.1007/s00371-026-04849-5](https://doi.org/10.1007/s00371-026-04849-5).

## Architecture

![BEM-UNet Architecture](architecturev2.png)

---

## 0. Environment Setup

```bash
conda create -n bemunet python=3.10
conda activate bemunet
```

**Install PyTorch:**
```bash
pip install torch==2.9.0 torchvision==0.24.0
```

**Install dependencies:**
```bash
pip install transformers==4.37.2 timm
pip install h5py scipy tensorboardX scikit-learn matplotlib
pip install SimpleITK medpy thop yacs ml_collections einops
```

**Install `causal-conv1d`, `mamba`, and `selective_scan` from source:**

```bash
git clone https://github.com/Dao-AILab/causal-conv1d
cd causal-conv1d
pip install --no-build-isolation .

git clone https://github.com/state-spaces/mamba
cd mamba
pip install --no-build-isolation -e .

git clone https://github.com/MzeroMiko/VMamba
cd VMamba/kernels/selective_scan
pip install --no-build-isolation .
```

---

## 1. Prepare the Dataset

### ISIC Datasets (Binary Skin Lesion Segmentation)

Download ISIC17 and ISIC18 (split 7:3) and place them as follows:

```
./data/isic2017/
    train/
        images/   *.png
        masks/    *.png
    val/
        images/   *.png
        masks/    *.png

./data/isic2018/
    train/
        images/   *.png
        masks/    *.png
    val/
        images/   *.png
        masks/    *.png
```

### Synapse Dataset (Multi-organ Segmentation)

Follow [Swin-UNet](https://github.com/HuCaoFighting/Swin-Unet) to download the Synapse dataset and place it as:

```
./data/Synapse/
    lists/
        lists_Synapse/
            all.lst
            test_vol.txt
            train.txt
    test_vol_h5/
        casexxxx.npy.h5
    train_npz/
        casexxxx_slicexxx.npz
```

---

## 2. Pre-trained Weights

Download the VMamba Small pre-trained weights (`vmamba_small_e238_ema.pth`) from [VMamba](https://github.com/MzeroMiko/VMamba) and place them in:

```
./pre_trained_weights/vmamba_small_e238_ema.pth
```

---

## 3. Train BEM-UNet

```bash
# Train on ISIC17 or ISIC18 (set `datasets` in configs/config_setting.py)
python train.py

# Train on Synapse
python train_synapse.py
```

#### Training Hyperparameters

| Setting | ISIC17/18 | Synapse |
|---|---|---|
| Optimizer | AdamW | AdamW |
| Learning rate | 0.001 | 0.001 |
| Scheduler | CosineAnnealingLR (T_max=50) | CosineAnnealingLR |
| Epochs | 300 | 300 |
| Batch size | 28 | 28 |
| Loss | BceDiceLoss (wb=1, wd=1) | CeDiceLoss (CE×1 + Dice×1) |
| Input size | 256 × 256 | 224 × 224 |

---

## 4. Best Checkpoints

The best trained checkpoints for each dataset are available on Google Drive:

[Download best checkpoints (Google Drive)](https://drive.google.com/drive/folders/1RAlOlFMRWWanGawP_baf2BPZWH2s8yKH)

To run inference with a downloaded checkpoint, set in `configs/config_setting.py`:
```python
only_test_and_save_figs = True
best_ckpt_path = 'PATH_TO_DOWNLOADED_CKPT'
img_save_path  = 'PATH_TO_SAVE_IMAGES'
```
Then run `python train.py`.

---

## 5. Acknowledgments

- [VMamba](https://github.com/MzeroMiko/VMamba) — backbone and pre-trained weights
- [Swin-UNet](https://github.com/HuCaoFighting/Swin-Unet) — dataset preparation reference
- [VM-UNet](https://arxiv.org/abs/2402.02491) — foundational SSM-based segmentation baseline

---

## Citation

If you find our work useful in your research or use our code or model, please cite our published paper:

> Ngo, D.-N., Hoang, V. T., & Le, V.-T. (2026). BEM-UNet: a boundary-enhanced state space UNet for medical image segmentation. *The Visual Computer, 42*, Article 635. https://doi.org/10.1007/s00371-026-04849-5

```bibtex
@article{ngo2026bemunet,
  title   = {BEM-UNet: a boundary-enhanced state space UNet for medical image segmentation},
  author  = {Ngo, Dong-Nguyen and Hoang, Vinh Truong and Le, Viet-Tuan},
  journal = {The Visual Computer},
  volume  = {42},
  pages   = {635},
  year    = {2026},
  doi     = {10.1007/s00371-026-04849-5}
}
```
