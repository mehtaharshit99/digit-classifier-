import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
from PIL import Image, ImageOps
from streamlit_drawable_canvas import st_canvas
from tensorflow.keras.models import load_model


MODEL_PATH = Path(__file__).with_name("cnn_digit_classifier.h5")
CANVAS_SIZE = 280
RESAMPLE_FILTER = getattr(Image, "Resampling", Image).LANCZOS


st.set_page_config(page_title="Digit Classifier", page_icon="0", layout="centered")


@st.cache_resource
def get_model():
    return load_model(MODEL_PATH)


def prepare_digit_image(image: Image.Image) -> tuple[Image.Image, np.ndarray]:
    """Convert a drawn or uploaded digit into the 28x28 MNIST-like tensor."""
    image = ImageOps.exif_transpose(image)

    if image.mode == "RGBA":
        background = Image.new("RGBA", image.size, (255, 255, 255, 255))
        background.alpha_composite(image)
        image = background.convert("L")
    else:
        image = image.convert("L")

    image = ImageOps.fit(image, (28, 28), method=RESAMPLE_FILTER)
    pixels = np.asarray(image, dtype=np.uint8)

    border_pixels = np.concatenate(
        [pixels[0, :], pixels[-1, :], pixels[:, 0], pixels[:, -1]]
    )
    if float(np.mean(border_pixels)) > 127:
        image = ImageOps.invert(image)
        pixels = np.asarray(image, dtype=np.uint8)

    normalized = pixels.astype("float32") / 255.0
    model_input = normalized.reshape(1, 28, 28, 1)
    return image, model_input


def predict_digit(image: Image.Image) -> tuple[int, np.ndarray, Image.Image]:
    processed_image, model_input = prepare_digit_image(image)
    probabilities = get_model().predict(model_input, verbose=0)[0]
    return int(np.argmax(probabilities)), probabilities, processed_image


def show_prediction(image: Image.Image, caption: str):
    predicted_digit, probabilities, processed_image = predict_digit(image)

    st.subheader(f"Prediction: {predicted_digit}")
    st.image(processed_image, caption=caption, width=120)

    chart_data = pd.DataFrame(
        {"digit": list(range(10)), "confidence": probabilities}
    ).set_index("digit")
    st.bar_chart(chart_data)

    st.caption(f"Confidence: {probabilities[predicted_digit] * 100:.2f}%")


st.title("Digit Classifier")
st.write("Draw a digit or upload a handwritten digit image.")

input_mode = st.radio(
    "Choose input method",
    ["Draw on screen", "Upload image"],
    horizontal=True,
)

if input_mode == "Draw on screen":
    canvas_result = st_canvas(
        fill_color="rgba(0, 0, 0, 0)",
        stroke_width=18,
        stroke_color="#ffffff",
        background_color="#000000",
        height=CANVAS_SIZE,
        width=CANVAS_SIZE,
        drawing_mode="freedraw",
        key="digit_canvas",
    )

    if st.button("Predict drawing", type="primary"):
        if canvas_result.image_data is None:
            st.warning("Draw a digit first.")
        else:
            canvas_image = Image.fromarray(canvas_result.image_data.astype("uint8"), "RGBA")
            if np.asarray(canvas_image.convert("L")).max() < 10:
                st.warning("Draw a digit first.")
            else:
                show_prediction(canvas_image, "Model input")

else:
    uploaded_file = st.file_uploader(
        "Upload a handwritten digit image",
        type=["png", "jpg", "jpeg"],
    )

    if uploaded_file is not None:
        uploaded_image = Image.open(uploaded_file)
        st.image(uploaded_image, caption="Uploaded image", use_container_width=True)
        show_prediction(uploaded_image, "Model input")
