---
title: AquaVision
emoji: 🌊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
---

# AquaVision

Underwater image classification with FUnIE-GAN V2 enhancement, a PyTorch YOLO detector, and an EfficientNet-B0 crop classifier. The detector runs on CUDA when available and otherwise falls back to CPU; OpenVINO is not used.

## Run locally

Python 3.10 or newer is recommended. Create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

You can also run `run_app.bat` on Windows after installing dependencies.

## Hugging Face Spaces deployment

This repository is configured for a Docker Space. Create a model repository and upload the three trained checkpoints there with these paths:

- `models/detector.pt` — the trained YOLO11s PyTorch checkpoint (`best(V4).pt`).
- `models/generator.zip` — the FUnIE-GAN V2 generator checkpoint.
- `models/classifier.zip` — the cleaned EfficientNet-B0 checkpoint.

Set the Space variable `AQUAVISION_MODEL_REPO` to that model repository ID, such as `your-account/aquavision-models`. For a private model repository, also add an access token as the Space secret `HF_TOKEN`. For a public model repository, no token is needed.

The Space uses CPU by default. It can use CUDA if you select GPU hardware in the Space settings.

## Model assets for local use

Model weights and datasets are excluded from Git. Obtain the project model assets separately and place them at these paths:

- `model/FUNIE-GAN/best_generator.zip` — FUnIE-GAN V2 generator checkpoint.
- `model/best(V4).pt` — trained YOLO11s PyTorch checkpoint.
- `best_efficientnet_b0_cleaned.zip` — cleaned 32-class EfficientNet checkpoint.
- `AquaVision_Classification_100plus/imagefolder_class_to_idx.json` and `AquaVision_Classification_100plus/class_mapping.json` — classifier label mappings.

Keep large weights in a Hugging Face model repository or Git LFS rather than committing them to ordinary Git.

## How it works

- **Enhanced classification:** FUnIE-GAN enhances the image, YOLO detects objects, and EfficientNet classifies the detected crops.
- **Direct classification:** YOLO detects objects in the original image and EfficientNet classifies the crops.
