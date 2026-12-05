"""AquaVision underwater image classification interface."""

import io
import sys
from pathlib import Path

import streamlit as st
import pandas as pd
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.pipeline import AquaVisionPipeline


st.set_page_config(
    page_title="AquaVision — Image Classification",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner="Loading AquaVision models (first launch may take longer)...")
def get_pipeline():
    pipeline = AquaVisionPipeline.get_instance()
    loaded = pipeline.load_models(load_detector=True)
    if loaded:
        pipeline.load_classifier()
    return pipeline, loaded


def image_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def main():
    pipeline, loaded = get_pipeline()
    st.title("🌊 AquaVision")
    st.caption("Underwater image classification")
    if not loaded:
        st.error(f"Could not load models: {pipeline.load_error}")
        st.stop()

    analysis_mode = st.radio(
        "Choose analysis",
        [
            "Enhanced classification (FUnIE-GAN + YOLOv11)",
            "Direct YOLOv11 classification",
        ],
        index=1,
    )
    confidence_threshold = st.sidebar.slider(
        "YOLOv11 confidence threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.25,
        step=0.05,
        help="Predictions below this confidence are marked as low confidence.",
    )
    enhance_quality = "High quality"
    if analysis_mode.startswith("Enhanced"):
        enhance_quality = st.radio(
            "Enhancement quality",
            ["High quality", "Normal"],
            index=1,
            horizontal=True,
            help="High quality processes the original resolution. Normal enhances a 253 × 253 version, then restores the original output dimensions for detection.",
        )

    sample_dir = PROJECT_ROOT / "openvino_test" / "pipeline_results"
    samples = {
        "Seagrass bed": sample_dir / "sample1_seagrass_1_original.jpg",
        "Lemon damselfish": sample_dir / "sample2_lemon_damsel_1_original.jpg",
        "Marine shrimp": sample_dir / "sample3_shrimp_1_original.jpg",
        "Ballan wrasse": sample_dir / "sample4_ballan_wrasse_1_original.jpg",
    }
    samples = {name: path for name, path in samples.items() if path.is_file()}
    source = st.radio("Image source", ["Upload image", "Sample image"], horizontal=True)
    image = None
    image_name = "aquavision_classification"
    if source == "Upload image":
        uploaded = st.file_uploader("Choose an underwater image", type=["jpg", "jpeg", "png", "webp"])
        if uploaded:
            image = Image.open(uploaded).convert("RGB")
            image_name = Path(uploaded.name).stem
    elif samples:
        selected = st.selectbox("Choose a sample", list(samples))
        image = Image.open(samples[selected]).convert("RGB")
        image_name = samples[selected].stem
    else:
        st.info("No sample images are available. Upload an image to continue.")

    if image is None:
        st.info("Choose or upload an image to continue.")
        return

    st.image(image, caption=f"Input image · {image.width} × {image.height}", width=420)
    if st.button("Classify image", type="primary"):
        enhance_first = analysis_mode.startswith("Enhanced")
        spinner_text = "Enhancing and classifying image..." if enhance_first else "Classifying image..."
        with st.spinner(spinner_text):
            try:
                result = pipeline.classify_image(
                    image,
                    enhance_first=enhance_first,
                    confidence_threshold=confidence_threshold,
                    enhance_quality=enhance_quality,
                )
            except Exception as exc:
                st.error(f"Classification failed: {exc}")
                st.stop()

        st.image(
            result["annotated_image"],
            caption="YOLOv11 detections",
            width=420,
        )
        st.subheader("YOLOv11 classification result")
        st.metric("Objects classified", sum(d["classifier_class"] is not None for d in result["detections"]))
        class_rows = []
        for index, detection in enumerate(result["detections"], start=1):
            class_rows.append({
                "Object": index,
                "Predicted class": detection["classifier_class"] or "Could not classify crop",
                "Class confidence": detection["classifier_confidence"],
                "Bounding box": ", ".join(str(round(float(v), 1)) for v in detection["box"]),
            })
        st.dataframe(pd.DataFrame(class_rows), width="stretch", hide_index=True)
        timing_cols = st.columns(4)
        timing_cols[0].metric("Enhancement", f"{result['enhancement_time_ms']:.1f} ms")
        timing_cols[1].metric("Detection", f"{result['detection_time_ms']:.1f} ms")
        timing_cols[2].metric("Classification", f"{result['classification_time_ms']:.1f} ms")
        timing_cols[3].metric("Total", f"{result['total_time_ms']:.1f} ms")
        st.caption("Each box is labeled with the classification result for that object crop.")
        st.download_button(
            "Download boxed image",
            data=image_bytes(result["annotated_image"]),
            file_name=f"{image_name}_boxed.png",
            mime="image/png",
        )


if __name__ == "__main__":
    main()
