"""AquaVision Inference Pipeline
Integrates the active FUnIE-GAN V2 generator, YOLO11s OpenVINO, and optional EfficientNet-B0 crop classification.
"""

import os
import sys
import time
import tempfile
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import numpy as np
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
import torch
from app.classifier import EfficientNetCropClassifier, canonical_label

# Ensure sandbox-friendly temp cache for OpenVINO and Ultralytics
_temp_cache = os.path.join(tempfile.gettempdir(), "aquavision_cache")
os.makedirs(_temp_cache, exist_ok=True)
os.environ["LOCALAPPDATA"] = _temp_cache
os.environ["APPDATA"] = _temp_cache
os.environ["YOLO_CONFIG_DIR"] = _temp_cache
os.environ["OPENVINO_TELEMETRY_OPT_IN"] = "0"

# OpenVINO
from openvino import Core

# Ultralytics NMS
from ultralytics.utils import nms

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
FUNIE_DIR = PROJECT_ROOT / "model" / "FUNIE-GAN"
FUNIE_CKPT_PATH = FUNIE_DIR / "best_generator.zip"
OPENVINO_DIR = PROJECT_ROOT / "openvino_test"
OPENVINO_XML_PATH = OPENVINO_DIR / "best.xml"
OPENVINO_META_PATH = OPENVINO_DIR / "metadata.yaml"
CLASSIFIER_DIR = PROJECT_ROOT / "AquaVision_Classification_100plus"
CLEANED_CLASSIFIER_CHECKPOINT = PROJECT_ROOT / "best_efficientnet_b0_cleaned.zip"

# Import FUnIEGeneratorV2 from FUNIE_DIR
if str(FUNIE_DIR) not in sys.path:
    sys.path.insert(0, str(FUNIE_DIR))
from models import FUnIEGeneratorV2


def load_metadata_classes(meta_path: Path) -> Dict[int, str]:
    """Parse class ID to class name mapping from metadata.yaml without extra dependencies."""
    classes = {}
    if not meta_path.exists():
        return classes
    with open(meta_path, "r", encoding="utf-8") as f:
        in_names = False
        for line in f:
            stripped = line.strip()
            if stripped.startswith("names:"):
                in_names = True
                continue
            if in_names:
                if stripped and ":" in stripped:
                    parts = stripped.split(":", 1)
                    try:
                        cid = int(parts[0].strip())
                        cname = parts[1].strip().strip('"\'')
                        classes[cid] = cname
                    except ValueError:
                        break
                else:
                    break
    return classes


# Color palette for classes (categorized)
CATEGORY_COLORS = {
    "Seagrass": (46, 204, 113),       # Emerald Green
    "FishCoral": (52, 152, 219),      # Dodger Blue
    "Fish1": (241, 196, 15),          # Sunflower Yellow
    "Jellyfish": (155, 89, 182),      # Amethyst Purple
    "Cuttlefish": (230, 126, 34),     # Carrot Orange
    "Turtle": (26, 188, 156),         # Turquoise
    "Starfish": (231, 76, 60),        # Alizarin Red
    "OBSEA": (52, 152, 219),          # Dodger Blue for OBSEA fish
    "Diver": (255, 105, 180),         # Hot Pink
    "Default": (0, 255, 200)          # Aqua Neon
}


def get_class_color(class_name: str) -> Tuple[int, int, int]:
    """Return an RGB color tuple based on the object's class category."""
    for category, color in CATEGORY_COLORS.items():
        if category.lower() in class_name.lower():
            return color
    return CATEGORY_COLORS["Default"]


class AquaVisionPipeline:
    """End-to-End AquaVision pipeline with FUnIE-GAN, YOLO11s and optional EfficientNet."""

    _instance = None

    def __init__(self):
        self.enhancement_model = None
        self.yolo_model = None
        self.infer_request = None
        self.openvino_device = None
        self.class_names: Dict[int, str] = {}
        self.classifiers: Dict[str, EfficientNetCropClassifier] = {}
        self.is_loaded = False
        self.load_error: Optional[str] = None

    @classmethod
    def get_instance(cls) -> "AquaVisionPipeline":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def load_models(self, load_detector: bool = True) -> bool:
        """Load FUnIE-GAN and optionally the OpenVINO detector."""
        if self.is_loaded:
            return True

        try:
            # 1. Load the active FUnIE-GAN V2 generator weights
            if not FUNIE_CKPT_PATH.exists():
                raise FileNotFoundError(f"FUnIE-GAN checkpoint not found at {FUNIE_CKPT_PATH}")

            ckpt = torch.load(FUNIE_CKPT_PATH, map_location="cpu", weights_only=False)
            gen = FUnIEGeneratorV2()
            # Generator-only exports are plain state dictionaries; training checkpoints
            # wrap the same weights in `generator_state_dict`.
            generator_state = ckpt.get("generator_state_dict", ckpt) if isinstance(ckpt, dict) else ckpt
            gen.load_state_dict(generator_state, strict=True)
            gen.eval()
            self.enhancement_model = gen

            if not load_detector:
                self.is_loaded = True
                self.load_error = None
                return True

            # 2. Load OpenVINO YOLO11s model
            if not OPENVINO_XML_PATH.exists():
                raise FileNotFoundError(f"OpenVINO model not found at {OPENVINO_XML_PATH}")

            core = Core()
            # Reuse OpenVINO's device-specific compiled model artifacts on later
            # launches. The first compile still creates the cache.
            openvino_cache = os.path.join(_temp_cache, "openvino_compiled")
            os.makedirs(openvino_cache, exist_ok=True)
            core.set_property({"CACHE_DIR": openvino_cache})
            available_devices = core.available_devices
            
            # Explicitly target GPU. Fail loudly if GPU is not available.
            target_device = "GPU"
            if "GPU" not in available_devices and not any("GPU" in d for d in available_devices):
                raise RuntimeError(
                    f"OpenVINO Intel GPU device not found! Available devices: {available_devices}. "
                    "Safety rule: Do not silently switch OpenVINO to CPU without explicit notice."
                )

            ov_model = core.read_model(str(OPENVINO_XML_PATH))
            compiled_ov = core.compile_model(ov_model, target_device)
            self.infer_request = compiled_ov.create_infer_request()
            self.openvino_device = str(compiled_ov.get_property("EXECUTION_DEVICES"))

            # 3. Load Metadata Class Names
            self.class_names = load_metadata_classes(OPENVINO_META_PATH)

            self.is_loaded = True
            self.load_error = None
            return True

        except Exception as e:
            self.load_error = str(e)
            self.is_loaded = False
            return False

    def load_classifier(self, _variant: Optional[str] = None) -> EfficientNetCropClassifier:
        """Load the cleaned 32-class EfficientNet checkpoint on demand."""
        variant = "Cleaned (32 classes)"
        if variant not in self.classifiers:
            if not CLEANED_CLASSIFIER_CHECKPOINT.is_file():
                raise FileNotFoundError(f"Cleaned classifier checkpoint not found: {CLEANED_CLASSIFIER_CHECKPOINT}")
            self.classifiers[variant] = EfficientNetCropClassifier(
                CLASSIFIER_DIR, checkpoint_path=CLEANED_CLASSIFIER_CHECKPOINT
            )
        return self.classifiers[variant]

    def classify_image(
        self,
        image: Image.Image,
        enhance_first: bool = False,
        confidence_threshold: float = 0.25,
        enhance_quality: str = "High quality",
    ) -> Dict[str, Any]:
        """Detect objects, classify crops, and optionally trade enhancement detail for speed."""
        started = time.perf_counter()
        if enhance_first:
            if enhance_quality == "Normal":
                original_size = image.size
                enhancement_input = image.resize((253, 253), Image.Resampling.LANCZOS)
                enhanced_small, enhancement_ms = self.enhance(enhancement_input)
                processed_image = (
                    enhanced_small.resize(original_size, Image.Resampling.LANCZOS)
                    if enhanced_small.size != original_size
                    else enhanced_small
                )
            elif enhance_quality == "High quality":
                processed_image, enhancement_ms = self.enhance(image)
            else:
                raise ValueError(f"Unknown enhancement quality: {enhance_quality}")
        else:
            processed_image, enhancement_ms = image, 0.0
        detections, detection_ms = self.detect(processed_image, conf_thres=confidence_threshold)
        classified_detections, classification_ms = self.classify_detections(processed_image, detections)
        annotated_image = self.annotate(processed_image, classified_detections, show_classifier=True)
        return {
            "image": processed_image,
            "annotated_image": annotated_image,
            "detections": classified_detections,
            "enhancement_time_ms": round(enhancement_ms, 2),
            "detection_time_ms": round(detection_ms, 2),
            "classification_time_ms": round(classification_ms, 2),
            "total_time_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }

    def enhance(self, image: Image.Image) -> Tuple[Image.Image, float]:
        """Enhance an underwater image using the active FUnIE-GAN V2 generator.
        
        Args:
            image: PIL Image (RGB)
        Returns:
            enhanced_image: PIL Image matching input image resolution
            latency_ms: Execution duration in milliseconds
        """
        if not self.is_loaded:
            raise RuntimeError(f"Pipeline models not loaded. Error: {self.load_error}")

        orig_w, orig_h = image.size
        t0 = time.perf_counter()

        # The generator was trained on 256x256 patches. Run it on overlapping
        # native-resolution patches to avoid shrinking large inputs before inference.
        tile_size = 256
        # A 32-pixel overlap keeps blending smooth while cutting the number of
        # model calls compared with the previous 64-pixel overlap.
        overlap = 32
        stride = tile_size - overlap

        def tile_starts(length: int) -> List[int]:
            if length <= tile_size:
                return [0]
            starts = list(range(0, length - tile_size + 1, stride))
            last = length - tile_size
            if starts[-1] != last:
                starts.append(last)
            return starts

        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        source = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0) * 2.0 - 1.0
        y_starts = tile_starts(orig_h)
        x_starts = tile_starts(orig_w)
        output = np.zeros((orig_h, orig_w, 3), dtype=np.float32)
        weight_sum = np.zeros((orig_h, orig_w, 1), dtype=np.float32)

        # A gently floored Hann window suppresses tile-edge artifacts while
        # ensuring every source pixel receives a nonzero contribution.
        axis_weight = np.maximum(np.hanning(tile_size).astype(np.float32), 0.05)
        tile_weight = np.outer(axis_weight, axis_weight)[..., None]

        with torch.inference_mode():
            for top in y_starts:
                for left in x_starts:
                    bottom = min(top + tile_size, orig_h)
                    right = min(left + tile_size, orig_w)
                    patch = source[:, :, top:bottom, left:right]
                    pad_h = tile_size - patch.shape[2]
                    pad_w = tile_size - patch.shape[3]
                    if pad_h or pad_w:
                        # Reflection keeps small border patches natural; replicate
                        # is needed when an image dimension is only one pixel.
                        patch_h, patch_w = patch.shape[2:]
                        mode = (
                            "reflect"
                            if min(patch_h, patch_w) > 1 and pad_h < patch_h and pad_w < patch_w
                            else "replicate"
                        )
                        patch = F.pad(patch, (0, pad_w, 0, pad_h), mode=mode)

                    predicted = self.enhancement_model(patch)
                    predicted = predicted[0, :, :bottom - top, :right - left]
                    predicted = predicted.permute(1, 2, 0).cpu().numpy()
                    predicted = np.clip((predicted + 1.0) / 2.0, 0.0, 1.0)

                    patch_weight = tile_weight[:bottom - top, :right - left]
                    output[top:bottom, left:right] += predicted * patch_weight
                    weight_sum[top:bottom, left:right] += patch_weight

        out_arr = np.clip(output / np.maximum(weight_sum, 1e-8), 0.0, 1.0)
        enhanced_img = Image.fromarray(np.round(out_arr * 255).astype(np.uint8), mode="RGB")
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return enhanced_img, latency_ms

    def detect(
        self,
        image: Image.Image,
        conf_thres: float = 0.25,
        iou_thres: float = 0.70,
        classes_filter: Optional[List[int]] = None
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Run YOLO11s object detection via OpenVINO on Intel GPU.
        
        Args:
            image: PIL Image (RGB)
            conf_thres: Confidence threshold [0.0 - 1.0]
            iou_thres: NMS IoU threshold [0.0 - 1.0]
            classes_filter: Optional list of class IDs to filter
        Returns:
            detections: List of detection dictionaries
            latency_ms: Inference execution time in milliseconds
        """
        if not self.is_loaded:
            raise RuntimeError(f"Pipeline models not loaded. Error: {self.load_error}")

        orig_w, orig_h = image.size

        # Preprocessing: 640x640 float32 [0, 1] in NCHW layout
        resized_640 = image.resize((640, 640), Image.Resampling.BILINEAR)
        arr_640 = np.asarray(resized_640, dtype=np.float32) / 255.0
        blob = np.transpose(arr_640, (2, 0, 1))[np.newaxis, ...]

        t0 = time.perf_counter()
        output = self.infer_request.infer([blob])
        raw_tensor = list(output.values())[0]  # Shape: (1, 40, 8400)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        # Postprocessing: NMS via Ultralytics utility
        pred_torch = torch.from_numpy(raw_tensor)
        nms_results = nms.non_max_suppression(
            pred_torch,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            classes=classes_filter,
            agnostic=False,
            max_det=300
        )
        det = nms_results[0]

        results = []
        if det is not None and len(det) > 0:
            scale_x = orig_w / 640.0
            scale_y = orig_h / 640.0
            for box in det:
                x1, y1, x2, y2, conf, cls_id = box.tolist()
                x1 = max(0.0, min(float(orig_w), x1 * scale_x))
                x2 = max(0.0, min(float(orig_w), x2 * scale_x))
                y1 = max(0.0, min(float(orig_h), y1 * scale_y))
                y2 = max(0.0, min(float(orig_h), y2 * scale_y))
                cls_id = int(cls_id)
                class_name = self.class_names.get(cls_id, f"Class {cls_id}")
                results.append({
                    "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    "confidence": round(conf, 4),
                    "class_id": cls_id,
                    "class_name": class_name,
                    "color": get_class_color(class_name)
                })

        return results, latency_ms

    def annotate(
        self,
        image: Image.Image,
        detections: List[Dict[str, Any]],
        box_thickness: int = 3,
        show_labels: bool = True,
        show_classifier: bool = False
    ) -> Image.Image:
        """Annotate a PIL Image with detected bounding boxes and labels."""
        annotated = image.copy()
        draw = ImageDraw.Draw(annotated)

        # Attempt to load a default font
        try:
            font = ImageFont.truetype("arial.ttf", size=max(14, int(image.height * 0.022)))
        except Exception:
            font = ImageFont.load_default()

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            color = det.get("color", (0, 255, 200))
            if show_classifier and "classifier_class" in det:
                eff_name = det.get("classifier_class") or "Classifier class not supported"
                eff_conf = det.get("classifier_confidence")
                eff_line = eff_name
                if eff_conf is not None:
                    eff_line += f" {eff_conf*100:.1f}%"
                label = eff_line
            else:
                label = f"{det['class_name']} {det['confidence']*100:.1f}%"

            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=box_thickness)

            if show_labels:
                # Text background
                bbox = draw.textbbox((x1, y1), label, font=font)
                text_w = bbox[2] - bbox[0]
                text_h = bbox[3] - bbox[1]
                
                # Position label above box if possible
                label_y1 = y1 - text_h - 6 if y1 - text_h - 6 >= 0 else y1 + 2
                label_y2 = label_y1 + text_h + 4
                label_x2 = min(image.width, x1 + text_w + 6)
                
                draw.rectangle([x1, label_y1, label_x2, label_y2], fill=color)
                # Black text on bright color badge
                draw.text((x1 + 3, label_y1 + 1), label, fill=(0, 0, 0), font=font)

        return annotated

    def classify_detections(
        self,
        image: Image.Image,
        detections: List[Dict[str, Any]],
        classifier_variant: str = "Original (33 classes)",
    ) -> Tuple[List[Dict[str, Any]], float]:
        """Classify valid detector crops while retaining YOLO labels and confidences."""
        classifier = self.load_classifier()
        started = time.perf_counter()
        crops: List[Image.Image] = []
        crop_detection_indices: List[int] = []
        results = [dict(d) for d in detections]
        width, height = image.size

        for index, det in enumerate(results):
            det.update({
                "classifier_class": None,
                "classifier_confidence": None,
                "agreement": None,
                "classification_status": "unsupported",
            })
            x1, y1, x2, y2 = det["box"]
            left = max(0, min(width, int(np.floor(x1))))
            top = max(0, min(height, int(np.floor(y1))))
            right = max(0, min(width, int(np.ceil(x2))))
            bottom = max(0, min(height, int(np.ceil(y2))))
            if right <= left or bottom <= top:
                det["classification_status"] = "invalid_box"
                continue
            crops.append(image.crop((left, top, right, bottom)).convert("RGB"))
            crop_detection_indices.append(index)

        predictions = classifier.predict_crops(crops)
        for detection_index, prediction in zip(crop_detection_indices, predictions):
            det = results[detection_index]
            det["classifier_class"] = prediction["class_name"]
            det["classifier_confidence"] = round(prediction["confidence"], 6)
            det["classification_status"] = "classified"
            det["agreement"] = (
                canonical_label(det["class_name"]) == canonical_label(prediction["class_name"])
            )
        return results, (time.perf_counter() - started) * 1000.0

    def process_three_model(
        self,
        image: Image.Image,
        conf_thres: float = 0.25,
        iou_thres: float = 0.70,
        run_enhancement: bool = True,
        classifier_variant: str = "Original (33 classes)",
    ) -> Dict[str, Any]:
        """Run optional enhancement, YOLO detection and EfficientNet crop classification."""
        started = time.perf_counter()
        out = self.process_complete(
            image,
            conf_thres=conf_thres,
            iou_thres=iou_thres,
            run_enhancement=run_enhancement,
            compare_original=False,
        )
        processed_image = out["enhanced_image"] if run_enhancement else image
        classified, classifier_ms = self.classify_detections(
            processed_image, out["enhanced_detections"], classifier_variant
        )
        out["detections"] = classified
        out["classification_time_ms"] = round(classifier_ms, 2)
        out["annotated_yolo"] = self.annotate(processed_image, out["enhanced_detections"])
        out["annotated_final"] = self.annotate(processed_image, classified, show_classifier=True)
        out["classified_count"] = sum(d["classification_status"] == "classified" for d in classified)
        out["unsupported_count"] = sum(
            d["classification_status"] == "Classifier class not supported" for d in classified
        )
        out["invalid_crop_count"] = sum(d["classification_status"] == "invalid_box" for d in classified)
        out["disagreement_count"] = sum(d["agreement"] is False for d in classified)
        out["total_time_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
        return out

    def process_complete(
        self,
        image: Image.Image,
        conf_thres: float = 0.25,
        iou_thres: float = 0.70,
        run_enhancement: bool = True,
        compare_original: bool = True
    ) -> Dict[str, Any]:
        """Complete workflow processing according to AquaVision specification."""
        out = {
            "original_image": image,
            "enhanced_image": None,
            "annotated_enhanced": None,
            "annotated_original": None,
            "enhancement_time_ms": 0.0,
            "detection_time_ms": 0.0,
            "total_time_ms": 0.0,
            "enhanced_detections": [],
            "original_detections": [],
            "class_counts_enhanced": {},
            "class_counts_original": {},
            "device": self.openvino_device
        }

        t_start_total = time.perf_counter()

        # Step 1: Enhancement
        if run_enhancement:
            enhanced_img, t_enh = self.enhance(image)
            out["enhanced_image"] = enhanced_img
            out["enhancement_time_ms"] = round(t_enh, 2)
            detect_target = enhanced_img
        else:
            detect_target = image

        # Step 2: YOLO Detection on enhanced image
        det_enh, t_det = self.detect(detect_target, conf_thres=conf_thres, iou_thres=iou_thres)
        out["enhanced_detections"] = det_enh
        out["detection_time_ms"] = round(t_det, 2)
        out["annotated_enhanced"] = self.annotate(detect_target, det_enh)

        # Compute class counts for enhanced
        counts_enh = {}
        for d in det_enh:
            cname = d["class_name"]
            counts_enh[cname] = counts_enh.get(cname, 0) + 1
        out["class_counts_enhanced"] = counts_enh

        # Step 3: Optional comparative detection on original image
        if compare_original and run_enhancement:
            det_orig, _ = self.detect(image, conf_thres=conf_thres, iou_thres=iou_thres)
            out["original_detections"] = det_orig
            out["annotated_original"] = self.annotate(image, det_orig)
            counts_orig = {}
            for d in det_orig:
                cname = d["class_name"]
                counts_orig[cname] = counts_orig.get(cname, 0) + 1
            out["class_counts_original"] = counts_orig

        out["total_time_ms"] = round((time.perf_counter() - t_start_total) * 1000.0, 2)
        return out
