# Semantic Segmentation for Autonomous Driving

[![GitHub clones since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/semantic-segmentation-for-autonomous-driving/clones.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/semantic-segmentation-for-autonomous-driving)
[![Unique cloners over 14 days](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/semantic-segmentation-for-autonomous-driving/cloners.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/semantic-segmentation-for-autonomous-driving)
[![Repository views since tracking began](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/semantic-segmentation-for-autonomous-driving/views.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/tree/engagement/semantic-segmentation-for-autonomous-driving)
[![I used this research](https://raw.githubusercontent.com/Bidhan-ghimire/Bidhan-ghimire/engagement/semantic-segmentation-for-autonomous-driving/used.svg)](https://github.com/Bidhan-ghimire/Bidhan-ghimire/issues/1#issuecomment-7968586874 "Add a public thumbs-up reaction to this project's comment")

![Teaser figure](assets/teaser.png)

This repository contains semantic segmentation experiments using **DeepLabV3+** (TensorFlow/Keras) with **ResNet18** and **ResNet50** backbones. The notebooks cover training and evaluation on **CamVid** and **Cityscapes**.

This project was completed as a **capstone project** for the course **Introduction to Deep Learning**, taught by **Dr. Stephen Scott** at the **University of Nebraska-Lincoln (UNL)** in **Spring 2022**.

## Compute environment (HPC)

Training and evaluation for this project were performed on the University of Nebraska Holland Computing Center (HCC) high-performance computing resources:
https://hcc.unl.edu/

HCC supports running JupyterLab notebooks within Slurm jobs (for example via Open OnDemand). If you want to reproduce runs on HCC, the official docs are helpful:
https://hcc.unl.edu/docs/applications/submitting_jupyter_code/

## Report

The project report is available at:

- `docs/report.pdf`




## Installation

Install dependencies using:

```bash
pip install -r requirements.txt
```

## Notes on `image-classifiers`

This project uses `classification_models.tfkeras`, which comes from the `image-classifiers` package.

- The provided `requirements.txt` pins `image-classifiers==0.2.0`.
- If you encounter import or version issues on your machine, try `image-classifiers==1.0.0b1` instead (update `requirements.txt` accordingly).

## Datasets

Datasets are **not** included in this repository. You must download them separately and configure dataset paths in the notebooks.

### CamVid

- Place CamVid images and labels on your machine.
- Update the dataset paths at the top of the CamVid notebooks to match your local folder layout.
- The CamVid pipeline expects a `labels_color.txt` file that maps RGB colors to class IDs.

### Cityscapes

- Cityscapes requires registration and manual download.
- The notebooks load Cityscapes via `tensorflow_datasets (tfds)`. Follow the instructions inside the Cityscapes notebook to set up the dataset locally.
- `src/datasets/labels.py` is required for label ID to `trainId` mapping (the notebook imports `labels` and `id2label` from it). Include proper attribution for that file.

## Model details

- **Architecture:** DeepLabV3+
- **Backbones supported:**
  - ResNet18
  - ResNet50
- **Model inputs:**
  - `image_size = [height, width]`
  - `num_classes` (number of segmentation classes)
- **Mask format:**
  - Masks are integer class IDs per pixel (sparse masks).
  - One-hot encoding is not required.

## Training defaults

- **Maximum epochs:** 100
- **Early stopping patience:** 4

## Notebooks

- `notebooks/01_prepare_camvid.ipynb`  
  Preprocess CamVid, convert RGB masks to class IDs, optional augmentation, and save arrays if needed.

- `notebooks/02_train_camvid.ipynb`  
  Train DeepLabV3+ on CamVid.

- `notebooks/03_evaluate_camvid.ipynb`  
  Evaluate a trained model (accuracy, MeanIoU, confusion matrix) and visualize predictions.

- `notebooks/04_cityscapes_experiments.ipynb`  
  Train and evaluate on Cityscapes using TFDS at different resolutions and backbones.




