# AquaVision

Underwater image classification with FUnIE-GAN V2 enhancement, YOLO detection, and an EfficientNet-B0 crop classifier.

## Setup

Python 3.10 or newer is recommended. Create and activate a virtual environment, then install dependencies:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

You can also run `run_app.bat` on Windows after installing dependencies.

## Model assets

Model weights and datasets are excluded from Git. Obtain the project model assets separately and place them at these paths:

- `model/FUNIE-GAN/best_generator.zip` — FUnIE-GAN V2 generator checkpoint.
- `openvino_test/best.xml` and `openvino_test/best.bin` — OpenVINO detector model pair; `openvino_test/metadata.yaml` provides class names.
- `best_efficientnet_b0_cleaned.zip` — cleaned 32-class EfficientNet checkpoint.
- `AquaVision_Classification_100plus/imagefolder_class_to_idx.json` and `AquaVision_Classification_100plus/class_mapping.json` — classifier label mappings.

The detector requires an Intel GPU supported by OpenVINO. Keep large weights in Git LFS or a separately hosted download; ordinary GitHub repositories reject individual files above 100 MB.

## How it works

- **Enhanced classification:** FUnIE-GAN enhances the image, YOLO detects objects, and EfficientNet classifies the detected crops.
- **Direct classification:** YOLO detects objects in the original image and EfficientNet classifies the crops.
