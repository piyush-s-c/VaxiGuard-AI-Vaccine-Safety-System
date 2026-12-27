
import json
import subprocess
import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer

from src.rag_system import (
    MODEL_NAME,
    PASSAGE_COLLECTION_NAME,
    retrieve_guidelines as shared_retrieve_guidelines,
)


# ==========================================
# 1. PROJECT CONFIGURATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "outputs" / "risk_model.joblib"
METRICS_PATH = BASE_DIR / "outputs" / "model_metrics.json"
DATA_PATH = BASE_DIR / "data" / "patient_records_clean.csv"

CHROMA_PATH = BASE_DIR / "outputs" / "chroma_store"

DASHBOARD_PATH = (
    BASE_DIR / "outputs" / "figures" / "dashboard.png"
)

FEATURE_COLUMNS = [
    "Age",
    "Biomarker_Level",
    "Pre_Existing_Conditions",
    "Vaccine_Dose_mcg",
    "Prior_Reaction_History"
]

SECTION_NAMES = [
    "All Sections",
    "Storage and Handling Requirements",
    "Dosing Guidance",
    "Contraindications and Warnings",
    "Adverse Event Documentation"
]


# ==========================================
# 2. STREAMLIT CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="VaxiGuard",
    page_icon="💉",
    layout="wide"
)


# ==========================================
# 3. LOAD ML RESOURCES
# ==========================================

@st.cache_resource
def load_ml_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_dataset():
    return pd.read_csv(DATA_PATH)


@st.cache_data
def load_metrics():

    with open(
        METRICS_PATH,
        "r",
        encoding="utf-8"
    ) as file:
        return json.load(file)


# ==========================================
# 4. LOAD SHARED RAG RESOURCES
# ==========================================

@st.cache_resource
def load_rag_resources():

    client = chromadb.PersistentClient(
        path=str(CHROMA_PATH)
    )

    collection = client.get_collection(
        name=PASSAGE_COLLECTION_NAME
    )

    embedding_model = SentenceTransformer(
        MODEL_NAME
    )

    return collection, embedding_model


# ==========================================
# 5. SHARED RAG RETRIEVAL
# ==========================================

def retrieve_app_guidelines(query, selected_section):

    collection, embedding_model = load_rag_resources()

    # Use the shared retrieval function.
    # Retrieve all available passages because the
    # selected-section filter is applied afterward.

    retrieved, latency = shared_retrieve_guidelines(
        collection=collection,
        embedding_model=embedding_model,
        query=query,
        top_k=collection.count()
    )

    if selected_section != "All Sections":

        retrieved = [
            item
            for item in retrieved
            if item["section"] == selected_section
        ]

    return retrieved[:3], latency


# ==========================================
# 6. HEADER
# ==========================================

st.title("💉 VaxiGuard")

st.subheader("AI-Powered Vaccine Safety Analysis")

st.info(
    "Educational demonstration only. This application "
    "does not provide clinical advice, vaccine eligibility "
    "decisions, or dose recommendations."
)

st.divider()


# ==========================================
# 7. SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("VaxiGuard Navigation")

selected_panel = st.sidebar.radio(
    "Select Dashboard Panel",
    [
        "Patient Risk Analysis",
        "Safety Guideline Retrieval",
        "AI-Generated Report",
        "Visualizations"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "VaxiGuard | Educational AI Project"
)


# ==========================================
# 8. PANEL 1 - MACHINE LEARNING
# ==========================================

if selected_panel == "Patient Risk Analysis":

    st.header("🧠 Patient Risk Analysis")

    st.write(
        "Explore the trained Machine Learning model "
        "using records from the educational dataset."
    )

    try:

        model = load_ml_model()
        df = load_dataset()
        metrics = load_metrics()

        st.success(
            "Machine Learning model loaded successfully!"
        )

        st.subheader("Model Performance")

        best_model = metrics["best_model"]
        model_metrics = metrics["models"][best_model]

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Accuracy",
            f"{model_metrics['accuracy'] * 100:.2f}%"
        )

        col2.metric(
            "Precision",
            f"{model_metrics['precision'] * 100:.2f}%"
        )

        col3.metric(
            "Recall",
            f"{model_metrics['recall'] * 100:.2f}%"
        )

        col4.metric(
            "F1 Score",
            f"{model_metrics['f1_score'] * 100:.2f}%"
        )

        st.write(f"**Selected model:** {best_model}")

        st.divider()

        # DATASET RECORD EXPLORER

        st.subheader("Dataset Record Explorer")

        record_index = st.selectbox(
            "Select a dataset record",
            options=range(len(df)),
            format_func=lambda index: (
                f"Record {index + 1} "
                f"(ID: {df.iloc[index]['Patient_ID']})"
            )
        )

        selected_record = df.iloc[record_index]

        display_columns = [
            "Patient_ID",
            "Age",
            "Biomarker_Level",
            "Pre_Existing_Conditions",
            "Vaccine_Dose_mcg",
            "Prior_Reaction_History"
        ]

        st.dataframe(
            selected_record[display_columns].to_frame().T,
            use_container_width=True,
            hide_index=True
        )

        # ML PREDICTION

        if st.button(
            "Run Educational ML Prediction",
            type="primary"
        ):

            input_data = pd.DataFrame(
                [
                    selected_record[
                        FEATURE_COLUMNS
                    ].to_dict()
                ]
            )

            prediction = model.predict(input_data)[0]

            st.subheader("Model Output")

            st.metric(
                "Predicted Reaction Score Class",
                str(prediction)
            )

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(
                    input_data
                )[0]

                classes = list(model.classes_)

                if 1 in classes:

                    positive_probability = probabilities[
                        classes.index(1)
                    ]

                    st.write(
                        "Model-estimated probability "
                        "for dataset class 1:"
                    )

                    st.progress(
                        float(positive_probability)
                    )

                    st.write(
                        f"{positive_probability * 100:.2f}%"
                    )

            st.warning(
                "This is an educational dataset classification "
                "output. It is not a real patient's medical risk "
                "assessment, diagnosis, or vaccine recommendation."
            )

        st.divider()

        st.caption(
            f"Dataset records available: {len(df)}"
        )

    except FileNotFoundError as error:

        st.error(
            f"Required project file not found: {error}"
        )

    except Exception as error:

        st.error(
            f"ML dashboard error: {error}"
        )


# ==========================================
# 9. PANEL 2 - RAG GUIDELINE RETRIEVAL
# ==========================================

elif selected_panel == "Safety Guideline Retrieval":

    st.header("📚 Safety Guideline Retrieval")

    st.write(
        "Search the vaccine safety knowledge base "
        "using the shared subsection-aware RAG system."
    )

    st.info(
        "Retrieval uses BGE embeddings and the stored "
        "subsection-level ChromaDB collection."
    )

    query = st.text_input(
        "Enter your guideline question",
        placeholder=(
            "Example: What are the vaccine storage requirements?"
        )
    )

    selected_section = st.selectbox(
        "Filter by guideline section",
        SECTION_NAMES
    )

    if st.button(
        "Search Safety Guidelines",
        type="primary"
    ):

        if not query.strip():

            st.warning(
                "Please enter a question before searching."
            )

        else:

            try:

                with st.spinner(
                    "Searching the guideline knowledge base..."
                ):

                    results, latency = retrieve_app_guidelines(
                        query.strip(),
                        selected_section
                    )

                if not results:

                    st.warning(
                        "No matching guideline passages were found."
                    )

                else:

                    st.success(
                        f"Retrieved {len(results)} relevant passages."
                    )

                    st.caption(
                        f"Retrieval latency: {latency:.4f} seconds"
                    )

                    st.subheader(
                        "Retrieved Guideline Passages"
                    )

                    for index, result in enumerate(
                        results,
                        start=1
                    ):

                        with st.expander(
                            f"Result {index}: {result['subsection']}",
                            expanded=True
                        ):

                            st.write(
                                f"**Section:** {result['section']}"
                            )

                            st.write(
                                f"**Subsection:** {result['subsection']}"
                            )

                            st.write(
                                f"**Distance:** "
                                f"{result['distance']:.4f}"
                            )

                            st.write(result["text"])

                st.caption(
                    "Distance is a retrieval metric, "
                    "not a confidence score."
                )

            except Exception as error:

                st.error(
                    f"RAG retrieval error: {error}"
                )

                st.info(
                    "Check that the subsection ChromaDB collection "
                    "exists and the BGE embedding model is available."
                )

    st.divider()

    st.caption(
        "Guideline retrieval is an educational information "
        "retrieval demonstration, not clinical advice."
    )


# ==========================================
# 10. PANEL 3 - GEMINI REPORT
# ==========================================

elif selected_panel == "AI-Generated Report":

    st.header("🤖 AI-Generated Report")

    st.write(
        "Generate a structured educational report "
        "using Machine Learning, RAG, and Gemini."
    )

    st.warning(
        "This report uses the first demonstration record "
        "from the educational dataset. It is not clinical advice."
    )

    if st.button(
        "Generate AI Report",
        type="primary"
    ):

        try:

            with st.spinner(
                "Generating report using ML, RAG and Gemini..."
            ):

                result = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "src.report_generator"
                    ],
                    cwd=str(BASE_DIR),
                    capture_output=True,
                    text=True,
                    timeout=300
                )

            if result.returncode != 0:

                st.error("Report generation failed.")

                st.code(result.stderr)

            else:

                st.success(
                    "AI report generated successfully!"
                )

                st.subheader("Generation Details")

                st.text(result.stdout)

                json_path = (
                    BASE_DIR
                    / "outputs"
                    / "reports"
                    / "vaxiguard_report.json"
                )

                markdown_path = (
                    BASE_DIR
                    / "outputs"
                    / "reports"
                    / "vaxiguard_report.md"
                )

                if markdown_path.exists():

                    st.subheader("Generated Report")

                    report_text = markdown_path.read_text(
                        encoding="utf-8"
                    )

                    st.markdown(report_text)

                    st.download_button(
                        "Download Markdown Report",
                        data=report_text,
                        file_name="vaxiguard_report.md",
                        mime="text/markdown"
                    )

                if json_path.exists():

                    json_text = json_path.read_text(
                        encoding="utf-8"
                    )

                    st.download_button(
                        "Download JSON Report",
                        data=json_text,
                        file_name="vaxiguard_report.json",
                        mime="application/json"
                    )

        except subprocess.TimeoutExpired:

            st.error(
                "Report generation took too long. "
                "Please try again."
            )

        except Exception as error:

            st.error(
                f"Dashboard error: {error}"
            )


# ==========================================
# 11. PANEL 4 - VISUALIZATIONS
# ==========================================

elif selected_panel == "Visualizations":

    st.header("📊 VaxiGuard Visualizations")

    st.write(
        "Explore the combined visualization of "
        "Machine Learning, Self-Attention, and module latency."
    )

    if DASHBOARD_PATH.exists():

        st.image(
            str(DASHBOARD_PATH),
            caption="VaxiGuard - AI Safety Analysis Dashboard",
            use_container_width=True
        )

        st.success(
            "Dashboard visualization loaded successfully."
        )

    else:

        st.warning(
            "Dashboard image not found. Generate it first."
        )

        st.code(
            "python -m src.dashboard_visualization",
            language="powershell"
        )

    st.caption(
        "The visualizations present educational model outputs "
        "and execution measurements, not clinical evidence."
    )


# ==========================================
# 12. FOOTER
# ==========================================

st.divider()

st.caption(
    "VaxiGuard | Educational AI Project | "
    "Not for clinical use."
)
