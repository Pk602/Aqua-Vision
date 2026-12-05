"""Gradio entry point for AquaVision on Hugging Face ZeroGPU Spaces."""

from __future__ import annotations

import gradio as gr
import spaces
import torch

from app.pipeline import AquaVisionPipeline


pipeline = AquaVisionPipeline.get_instance()
models_ready = pipeline.load_models(load_detector=True)
model_error = pipeline.load_error
if models_ready:
    try:
        pipeline.load_classifier()
    except Exception as exc:
        models_ready = False
        model_error = str(exc)


@spaces.GPU(duration=120)
def classify(image, enhance, quality, confidence):
    if image is None:
        raise gr.Error("Upload an underwater image first.")
    if not models_ready:
        raise gr.Error(f"AquaVision models could not be loaded: {model_error}")

    result = pipeline.classify_image(
        image,
        enhance_first=enhance,
        confidence_threshold=confidence,
        enhance_quality=quality,
    )
    rows = [
        {
            "Object": index,
            "Detector label": detection["class_name"],
            "Predicted class": detection["classifier_class"] or "Could not classify crop",
            "Class confidence": detection["classifier_confidence"],
            "Bounding box": [round(float(value), 1) for value in detection["box"]],
        }
        for index, detection in enumerate(result["detections"], start=1)
    ]
    timings = {
        "Enhancement (ms)": result["enhancement_time_ms"],
        "Detection (ms)": result["detection_time_ms"],
        "Classification (ms)": result["classification_time_ms"],
        "Total (ms)": result["total_time_ms"],
        "Inference device": pipeline.device,
    }
    return result["image"], result["annotated_image"], rows, timings


with gr.Blocks(title="AquaVision") as demo:
    gr.Markdown(
        "# 🌊 AquaVision\n"
        "Underwater image detection and crop classification with YOLO and EfficientNet. "
        "ZeroGPU is requested only when you run an analysis."
    )
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="pil", label="Upload an underwater image")
            enhance = gr.Checkbox(label="Enhance with FUnIE-GAN", value=False)
            quality = gr.Radio(
                ["High quality", "Normal"],
                value="Normal",
                label="Enhancement quality",
            )
            confidence = gr.Slider(
                minimum=0,
                maximum=1,
                value=0.25,
                step=0.05,
                label="YOLO confidence threshold",
            )
            submit = gr.Button("Classify image", variant="primary")
        with gr.Column():
            processed_image = gr.Image(label="Image sent to detector")
            annotated_image = gr.Image(label="Detections and classifications")
    detections = gr.JSON(label="Classifications")
    timings = gr.JSON(label="Inference details")

    submit.click(
        fn=classify,
        inputs=[input_image, enhance, quality, confidence],
        outputs=[processed_image, annotated_image, detections, timings],
    )

if __name__ == "__main__":
    demo.queue().launch()
