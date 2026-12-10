# PROJECT 05
# INTERACTIVE MACHINE LEARNING WEB APPLICATION

import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.datasets import load_breast_cancer


# ---------------------------------
# 1. PAGE CONFIGURATION
# ---------------------------------

st.set_page_config(
    page_title="AI Prediction System",
    page_icon="🤖",
    layout="wide"
)


# ---------------------------------
# 2. CUSTOM CSS
# ---------------------------------

st.markdown("""
<style>

.main {
    background-color: #f5f7fb;
}

h1 {
    color: #173b67;
    text-align: center;
}

.subtitle {
    text-align: center;
    color: gray;
    font-size: 18px;
}

div.stButton > button {
    background-color: #1769aa;
    color: white;
    width: 100%;
    height: 50px;
    border-radius: 10px;
    font-size: 18px;
    font-weight: bold;
}

div.stButton > button:hover {
    background-color: #0d4777;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# ---------------------------------
# 3. LOAD MACHINE LEARNING MODEL
# ---------------------------------

@st.cache_resource
def load_model():

    return joblib.load("decision_tree_model.pkl")


try:

    model = load_model()

except Exception as e:

    st.error(
        "Unable to load the model. "
        "Check whether decision_tree_model.pkl exists "
        "and whether Scikit-Learn versions match."
    )

    st.stop()


# ---------------------------------
# 4. LOAD DATASET INFORMATION
# ---------------------------------

cancer = load_breast_cancer()

feature_names = cancer.feature_names

feature_data = pd.DataFrame(
    cancer.data,
    columns=feature_names
)


# ---------------------------------
# 5. APPLICATION HEADER
# ---------------------------------

st.title("🤖 AI Tumour Classification System")

st.markdown(
    '<p class="subtitle">'
    'Interactive Machine Learning Prediction Application'
    '</p>',
    unsafe_allow_html=True
)

st.divider()


# ---------------------------------
# 6. INFORMATION CARDS
# ---------------------------------

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "ML Algorithm",
        "Decision Tree"
    )

with col2:

    st.metric(
        "Dataset Features",
        "30"
    )

with col3:

    st.metric(
        "Prediction Type",
        "Classification"
    )


st.divider()


# ---------------------------------
# 7. USER INPUT SECTION
# ---------------------------------

st.subheader("📊 Enter Input Parameters")

st.write(
    "Adjust the sliders below to provide "
    "the input measurements for prediction."
)

input_values = {}


with st.form("prediction_form"):

    columns = st.columns(3)

    for i, feature in enumerate(feature_names):

        min_value = float(feature_data[feature].min())

        max_value = float(feature_data[feature].max())

        default_value = float(feature_data[feature].mean())

        step_value = max(
            (max_value - min_value) / 100,
            0.001
        )

        with columns[i % 3]:

            input_values[feature] = st.slider(
                feature.replace("_", " ").title(),
                min_value=min_value,
                max_value=max_value,
                value=default_value,
                step=step_value
            )

    st.divider()

    predict_button = st.form_submit_button(
        "🚀 Predict Result"
    )


# ---------------------------------
# 8. MACHINE LEARNING PREDICTION
# ---------------------------------

if predict_button:

    input_df = pd.DataFrame(
        [input_values],
        columns=feature_names
    )

    prediction = model.predict(input_df)[0]

    probabilities = model.predict_proba(input_df)[0]

    st.divider()

    st.subheader("📈 Prediction Results")

    if prediction == 0:

        st.error(
            "Prediction: MALIGNANT"
        )

    else:

        st.success(
            "Prediction: BENIGN"
        )

    st.write(
        "Prediction Probability:"
    )

    for class_id, probability in zip(
        model.classes_,
        probabilities
    ):

        label = (
            "Malignant" if class_id == 0
            else "Benign"
        )

        st.write(
            f"{label}: {probability * 100:.2f}%"
        )

        st.progress(float(probability))

    st.info(
        "This is an educational Machine Learning demonstration, "
        "not a medical diagnosis. Do not use these predictions "
        "for healthcare decisions."
    )


# ---------------------------------
# 9. FOOTER
# ---------------------------------

st.divider()

st.markdown(
    """
    <center>
    <p>
    Developed using Python, Streamlit and Scikit-Learn
    <br>
    Project 05 - Interactive Machine Learning Web App
    </p>
    </center>
    """,
    unsafe_allow_html=True
)