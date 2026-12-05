---
title: AquaVision
emoji: 🌊
colorFrom: blue
colorTo: green
sdk: gradio
python_version: "3.12"
app_file: app.py
---

# AquaVision

Underwater image classification with FUnIE-GAN V2 enhancement, a PyTorch YOLO detector, and an EfficientNet-B0 crop classifier. This Space uses Gradio and Hugging Face ZeroGPU; OpenVINO is not used.

## Hugging Face Space

This Space uses the free ZeroGPU hardware. ZeroGPU currently requires Gradio and a supported PyTorch version. GPU inference is wrapped with `@spaces.GPU` and the models are loaded at app startup.

The Space repository must contain these model checkpoints:

- `model/best(V4).pt` — trained YOLO11s detector.
- `model/FUNIE-GAN/best_generator.zip` — FUnIE-GAN V2 generator.
- `best_efficientnet_b0_cleaned.zip` — cleaned 32-class EfficientNet checkpoint.

These files total about 47 MB. They are intentionally excluded from the GitHub repository and must be uploaded to this Space. `AquaVision_Classification_100plus/class_mapping.json` and `imagefolder_class_to_idx.json` are included in the source.

## Run locally

Python 3.10 or newer is recommended. Create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install gradio spaces
python app.py
```

Hugging Face Spaces provides Gradio and `spaces` in its runtime.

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
