"""EfficientNet-B0 crop classifier for AquaVision detections."""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from PIL import Image
from torchvision import models, transforms


def canonical_label(value: str) -> str:
    """Normalize display labels for semantic comparison across model metadata."""
    return "".join(re.findall(r"[a-z0-9]+", value.casefold()))


class EfficientNetCropClassifier:
    """Strictly load and run a trained 32- or 33-class EfficientNet checkpoint."""

    def __init__(
        self,
        artifact_dir: Path,
        device: torch.device | None = None,
        checkpoint_path: Path | None = None,
    ):
        self.artifact_dir = Path(artifact_dir)
        self.checkpoint_path = Path(checkpoint_path) if checkpoint_path else self.artifact_dir / "best_efficientnet_b0_classifier.pth"
        mapping_path = self.artifact_dir / "imagefolder_class_to_idx.json"
        labels_path = self.artifact_dir / "class_mapping.json"
        for path in (self.checkpoint_path, mapping_path, labels_path):
            if not path.is_file():
                raise FileNotFoundError(f"Required classifier artifact not found: {path}")

        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.imagefolder_map: Dict[str, int] = json.loads(mapping_path.read_text(encoding="utf-8"))
        mapping = json.loads(labels_path.read_text(encoding="utf-8"))
        id_to_label = mapping.get("new_id_to_name")
        if not isinstance(id_to_label, dict):
            raise ValueError("class_mapping.json is missing new_id_to_name")

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
            raise ValueError("Expected a checkpoint dictionary containing model_state_dict")
        if checkpoint.get("model_name") != "efficientnet_b0":
            raise ValueError(f"Unexpected classifier architecture: {checkpoint.get('model_name')!r}")

        self.class_names: Sequence[str] = checkpoint.get("class_names", [])
        self.class_to_idx = checkpoint.get("class_to_idx", {})
        self.num_classes = int(checkpoint.get("num_classes", -1))
        if self.num_classes not in (32, 33) or len(self.class_names) != self.num_classes:
            raise ValueError(f"Expected 32 or 33 classifier classes; checkpoint declares {self.num_classes}")
        expected_map = {name: index for index, name in enumerate(self.class_names)}
        if self.class_to_idx != expected_map:
            raise ValueError("Checkpoint class_to_idx does not match its class_names ordering")
        if any(name not in self.imagefolder_map for name in self.class_names):
            raise ValueError("Checkpoint contains classes missing from imagefolder_class_to_idx.json")

        self.idx_to_label: Dict[int, str] = {}
        for folder_name, class_id in self.class_to_idx.items():
            if not 0 <= int(class_id) < self.num_classes:
                raise ValueError(f"Invalid class index {class_id} for {folder_name}")
            # Resolve each folder through the original 33-class mapping. This also
            # preserves correct labels when the cleaned checkpoint omits a class.
            original_id = self.imagefolder_map[folder_name]
            label = id_to_label.get(str(original_id))
            if not label:
                raise ValueError(f"class_mapping.json has no display label for class {class_id}")
            if self.class_names[int(class_id)] != folder_name:
                raise ValueError(f"Checkpoint class ordering mismatch at class {class_id}")
            self.idx_to_label[int(class_id)] = label

        if int(checkpoint.get("image_size", -1)) != 224:
            raise ValueError("Checkpoint image_size is not 224")

        # Matches the training notebook's eval_transform: Resize(256),
        # CenterCrop(224), ToTensor, then ImageNet normalization.
        self.transform = transforms.Compose([
            transforms.Resize(256, interpolation=transforms.InterpolationMode.BILINEAR),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ])

        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = torch.nn.Linear(in_features, self.num_classes)
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model = model.to(self.device).eval()
        self.name_to_idx = {canonical_label(v): k for k, v in self.idx_to_label.items()}

    def predict_crops(self, crops: List[Image.Image]) -> List[Dict[str, Any]]:
        """Classify RGB PIL crops as one batch; empty input returns an empty list."""
        if not crops:
            return []
        tensors = torch.stack([self.transform(crop.convert("RGB")) for crop in crops]).to(self.device)
        with torch.inference_mode():
            probabilities = self.model(tensors).softmax(dim=1)
            confidences, indices = probabilities.max(dim=1)
        return [
            {
                "class_id": int(class_id),
                "class_name": self.idx_to_label[int(class_id)],
                "confidence": float(confidence),
            }
            for class_id, confidence in zip(indices.cpu().tolist(), confidences.cpu().tolist())
        ]
