# Build an elegant, nature-inspired interface for rice leaf disease classification.

import hashlib

import streamlit as st

from src.rice_leaf_app.predictor import (
    CLASS_NAMES,
    load_prediction_model,
    predict_image,
)


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="RiceGuard | Rice Leaf Analysis",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="collapsed",
)


# --------------------------------------------------
# MODEL LOADING
# --------------------------------------------------

# Cache the trained model so it is loaded only once per application session.

@st.cache_resource
def get_model():
    return load_prediction_model()


# --------------------------------------------------
# VISUAL STYLING
# --------------------------------------------------

# Ivory background, forest green primary colour and sparing terracotta accents.

st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

        :root {
            --bg: #ECE9DC;
            --surface: #FBF9F3;
            --surface-strip: #F3F0E4;
            --surface-inset: #EFEDDF;
            --green: #2F4A3A;
            --green-hover: #263E30;
            --green-tint: #E4EADA;
            --green-tint-border: #A9B896;
            --terracotta: #B5694B;
            --terracotta-text: #9A4E33;
            --terracotta-tint: #F1DDD2;
            --terracotta-tint-border: #DDB9A6;
            --text: #1F2A24;
            --muted: #4F5B52;
            --border: #BDB7A0;
            --border-soft: #D2CCB7;
            --track: #E1DDCC;
            --track-border: #CFC9B3;
        }

        html, body, .stApp, [class*="st-"], button, input {
            font-family: 'Inter', system-ui, sans-serif;
        }

        .stApp {
            background-color: var(--bg);
            color: var(--text);
        }

        .block-container {
            max-width: 1440px;
            padding-top: 1.5rem;
            padding-bottom: 1rem;
            padding-left: 2rem;
            padding-right: 2rem;
        }

        [data-testid="stHeader"] {
            background-color: transparent;
        }

        #MainMenu, footer {
            visibility: hidden;
        }

        /* ---------- Header ---------- */

        .app-header {
            padding-bottom: 14px;
            border-bottom: 2px solid var(--green);
            margin-bottom: 4px;
        }

        .brand {
            display: flex;
            align-items: center;
            gap: 10px;
            color: var(--green);
            font-size: 14px;
            font-weight: 600;
            letter-spacing: 0.02em;
        }

        .brand-logo {
            display: flex;
            padding: 7px;
            background: var(--surface);
            border: 1px solid var(--border);
            border-radius: 9px;
            box-shadow: 0 1px 3px rgba(37, 48, 42, 0.18);
        }

        .hero-title {
            font-size: 28px;
            font-weight: 600;
            letter-spacing: -0.015em;
            color: var(--text);
            line-height: 1.2;
            margin: 8px 0 4px;
        }

        .hero-description {
            color: var(--muted);
            font-size: 15px;
            line-height: 1.5;
        }

        /* ---------- Panels (bordered Streamlit containers) ---------- */

        /* Each column acts as a panel, so no newer Streamlit features are needed. */

        [data-testid="stHorizontalBlock"] {
            align-items: stretch;
        }

        [data-testid="column"],
        [data-testid="stColumn"] {
            background-color: var(--surface);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 0 1.5rem 1.5rem !important;
            overflow: hidden;
            box-shadow: 0 1px 2px rgba(37, 48, 42, 0.10),
                        0 8px 24px rgba(37, 48, 42, 0.10);
        }

        .panel-head {
            background: var(--surface-strip);
            border-bottom: 1px solid var(--border-soft);
            margin: 0 -1.5rem 1rem;
            padding: 14px 24px 12px;
        }

        .section-heading {
            color: var(--text);
            font-size: 19px;
            font-weight: 600;
            margin-bottom: 4px;
        }

        .section-number {
            color: var(--terracotta-text);
            background: var(--terracotta-tint);
            border: 1px solid var(--terracotta-tint-border);
            border-radius: 6px;
            padding: 1px 7px;
            margin-right: 4px;
            font-size: 15px;
        }

        .section-description {
            color: var(--muted);
            font-size: 15px;
            line-height: 1.5;
        }

        .muted {
            color: var(--muted);
            font-size: 13px;
        }

        /* ---------- Empty state ---------- */

        .empty-state {
            display: flex;
            flex-direction: column;
            justify-content: center;
            align-items: center;
            gap: 6px;
            min-height: 230px;
            text-align: center;
            background: var(--surface-strip);
            border: 1px solid var(--border-soft);
            border-radius: 12px;
            box-shadow: inset 0 2px 6px rgba(37, 48, 42, 0.06);
        }

        .empty-title {
            color: var(--green);
            font-size: 17px;
            font-weight: 600;
        }

        .empty-description {
            color: var(--muted);
            font-size: 13px;
        }

        /* ---------- Prediction result ---------- */

        .result-hero {
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            padding: 16px 20px;
            background: var(--green-tint);
            border: 1px solid var(--green-tint-border);
            border-radius: 12px;
            box-shadow: 0 1px 2px rgba(37, 48, 42, 0.12),
                        0 4px 12px rgba(37, 48, 42, 0.08);
            margin-bottom: 14px;
        }

        .result-label {
            color: var(--muted);
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.08em;
            text-transform: uppercase;
        }

        .result-rule {
            width: 36px;
            height: 3px;
            border-radius: 2px;
            background: var(--terracotta);
            margin: 8px 0 10px;
        }

        .result-name {
            color: var(--green);
            font-size: 34px;
            font-weight: 600;
            letter-spacing: -0.02em;
            line-height: 1.1;
        }

        .confidence-pill {
            margin-top: 14px;
            font-size: 13px;
            font-weight: 600;
            color: var(--surface);
            background: var(--green);
            border-radius: 999px;
            padding: 5px 12px;
        }

        .bar-row {
            margin-top: 12px;
        }

        .bar-text {
            display: flex;
            justify-content: space-between;
            font-size: 14px;
            color: var(--text);
            margin-bottom: 7px;
        }

        .bar-track {
            height: 10px;
            box-sizing: border-box;
            background: var(--track);
            border: 1px solid var(--track-border);
            border-radius: 5px;
            overflow: hidden;
        }

        .bar-fill {
            height: 100%;
            background: var(--green);
            border-radius: 5px;
        }

        /* ---------- Upload area ---------- */

        [data-testid="stFileUploader"] section {
            background-color: var(--surface-inset);
            border: 2px dashed #7C8F72;
            border-radius: 12px;
            padding: 1rem;
            box-shadow: inset 0 2px 6px rgba(37, 48, 42, 0.07);
        }

        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploader"] section small,
        [data-testid="stFileUploader"] section span {
            color: var(--muted);
        }

        /* Browse Files: outlined secondary button. */

        [data-testid="stFileUploader"] section button {
            background-color: var(--surface);
            color: var(--green);
            border: 1.5px solid var(--green);
            border-radius: 9px;
            font-weight: 600;
            min-height: 44px;
            box-shadow: 0 1px 3px rgba(37, 48, 42, 0.15);
        }

        [data-testid="stFileUploader"] section button:hover {
            background-color: var(--green-tint);
            color: var(--green);
            border-color: var(--green);
        }

        /* Hide the default uploaded-file chip; the preview shows the name. */

        [data-testid="stFileUploaderFile"] {
            display: none;
        }

        /* Keep uploaded images contained within the preview area. */

        [data-testid="stImage"] img {
            max-height: 230px;
            object-fit: contain;
            border-radius: 12px;
            border: 1px solid var(--border);
            box-shadow: 0 4px 14px rgba(37, 48, 42, 0.18);
        }

        [data-testid="stImageCaption"] {
            color: var(--muted);
            font-size: 13px;
        }

        /* ---------- Primary analysis button ---------- */

        div.stButton > button {
            background-color: var(--green);
            color: var(--surface);
            border: 1px solid #223829;
            border-radius: 9px;
            min-height: 46px;
            font-weight: 600;
            width: 100%;
            box-shadow: 0 1px 2px rgba(37, 48, 42, 0.3),
                        0 4px 10px rgba(47, 74, 58, 0.25);
            transition: background-color 0.2s ease;
        }

        div.stButton > button:hover {
            background-color: var(--green-hover);
            color: var(--surface);
            border-color: #223829;
        }

        div.stButton > button:disabled {
            background-color: #DCD8C8;
            color: #5E6A61;
            border-color: #C4BEA9;
            box-shadow: none;
        }

        /* ---------- Disclaimer and footer ---------- */

        .disclaimer {
            display: flex;
            flex-direction: column;
            gap: 6px;
            margin-top: 14px;
            padding: 12px 18px;
            background: #F6F3E9;
            border: 1px solid #C9C3AE;
            border-radius: 10px;
            box-shadow: 0 1px 2px rgba(37, 48, 42, 0.08);
            color: var(--muted);
            font-size: 12.5px;
            line-height: 1.5;
        }

        .disclaimer .footer-line {
            color: var(--green);
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# APPLICATION HEADER
# --------------------------------------------------

# Introduce RiceGuard with a simple, understated brand identity.

st.markdown(
    """
    <div class="app-header">
        <div class="brand">
            <span class="brand-logo">
                <svg width="22" height="22" viewBox="0 0 24 24" fill="none"
                     stroke="#2F4A3A" stroke-width="1.8" stroke-linecap="round"
                     stroke-linejoin="round" aria-hidden="true">
                    <path d="M5 19C5 10 10 5 20 4c0 10-5 15-15 15z"/>
                    <path d="M5 19L14 10"/>
                </svg>
            </span>
            RiceGuard
        </div>
        <div class="hero-title">Rice Leaf Analysis</div>
        <div class="hero-description">
            Identify potential rice leaf diseases using a custom
            Convolutional Neural Network trained from scratch.
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# MAIN WORKSPACE
# --------------------------------------------------

# Keep image upload and prediction results in separate columns.

upload_column, result_column = st.columns([1, 1], gap="large")


# --------------------------------------------------
# IMAGE UPLOAD AND PREVIEW
# --------------------------------------------------

with upload_column:

    with st.container():

        st.markdown(
            """
            <div class="panel-head">
                <div class="section-heading">
                    <span class="section-number">01</span> · Upload image
                </div>
                <div class="section-description">
                    Choose a clear image of a rice leaf to begin.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        uploaded_file = st.file_uploader(
            "Choose an image",
            type=["jpg", "jpeg", "png"],
            help="Supported formats: JPG, JPEG and PNG.",
            label_visibility="collapsed",
        )

        if uploaded_file is not None:

            image_bytes = uploaded_file.getvalue()

            current_image_hash = hashlib.sha256(
                image_bytes
            ).hexdigest()

            # Clear previous results whenever a different image is uploaded.

            if st.session_state.get("prediction_image_hash") != current_image_hash:
                st.session_state.pop("prediction_result", None)
                st.session_state.pop("prediction_image_hash", None)

            analyse_clicked = st.button(
                "Analyse Rice Leaf",
                type="primary",
                use_container_width=True,
            )

            # Run the trained CNN only when the user clicks the analysis button.

            if analyse_clicked:

                try:
                    with st.spinner("Analysing the rice leaf image..."):

                        model = get_model()

                        result = predict_image(
                            model,
                            image_bytes,
                        )

                        st.session_state["prediction_result"] = result
                        st.session_state["prediction_image_hash"] = current_image_hash

                except Exception:
                    st.session_state.pop("prediction_result", None)
                    st.session_state.pop("prediction_image_hash", None)

                    st.error(
                        "We couldn't analyse this image. "
                        "Please try another JPG or PNG image."
                    )

            st.image(
                image_bytes,
                caption=uploaded_file.name,
                use_column_width=True,
            )

        else:

            # Inactive button shown until an image is chosen.

            st.button(
                "Analyse Rice Leaf",
                type="primary",
                use_container_width=True,
                disabled=True,
            )


# --------------------------------------------------
# PREDICTION RESULTS
# --------------------------------------------------

with result_column:

    with st.container():

        st.markdown(
            """
            <div class="panel-head">
                <div class="section-heading">
                    <span class="section-number">02</span> · Analysis Results
                </div>
                <div class="section-description">
                    View the predicted category and model confidence.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        result_is_available = (
            uploaded_file is not None
            and st.session_state.get("prediction_image_hash")
            == hashlib.sha256(uploaded_file.getvalue()).hexdigest()
            and "prediction_result" in st.session_state
        )

        if result_is_available:

            result = st.session_state["prediction_result"]

            predicted_class = result["predicted_class"]
            confidence = result["confidence"]

            readable_class = predicted_class.replace("_", " ").title()

            st.markdown(
                f"""
                <div class="result-hero">
                    <div class="result-label">Predicted category</div>
                    <div class="result-rule"></div>
                    <div class="result-name">{readable_class}</div>
                    <div class="confidence-pill">
                        Model confidence · {confidence:.1%}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.markdown(
                '<div class="result-label">Top three predictions</div>',
                unsafe_allow_html=True,
            )

            top_three = sorted(
                enumerate(result["probabilities"]),
                key=lambda item: item[1],
                reverse=True,
            )[:3]

            bars_html = ""

            for class_index, probability in top_three:

                class_name = CLASS_NAMES[class_index]
                readable_name = class_name.replace("_", " ").title()
                percentage = float(probability) * 100

                bars_html += f"""
                <div class="bar-row">
                    <div class="bar-text">
                        <span>{readable_name}</span>
                        <span style="font-weight:500;">{percentage:.1f}%</span>
                    </div>
                    <div class="bar-track">
                        <div class="bar-fill" style="width:{percentage:.1f}%;"></div>
                    </div>
                </div>
                """

            st.markdown(bars_html, unsafe_allow_html=True)

        else:

            st.markdown(
                """
                <div class="empty-state">
                    <svg width="32" height="32" viewBox="0 0 24 24" fill="none"
                         stroke="#2F4A3A" stroke-width="1.6" stroke-linecap="round"
                         stroke-linejoin="round" aria-hidden="true">
                        <path d="M4 20V4M4 20h16M8 16v-4M12 16V8M16 16v-6"/>
                    </svg>
                    <div class="empty-title">Awaiting Analysis</div>
                    <div class="empty-description">
                        Your prediction results will appear here.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# --------------------------------------------------
# FOOTER AND DISCLAIMER
# --------------------------------------------------

# Clearly communicate that model predictions are experimental.

st.markdown(
    """
    <div class="disclaimer">
        <span>
            Predictions are experimental and should not be treated as
            confirmed agricultural diagnoses. Consult a qualified
            agricultural specialist before making treatment decisions.
        </span>
        <span class="footer-line">
            RiceGuard · Rice Leaf Disease Classification · Academic Mini Project
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)