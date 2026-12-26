
# VaxiGuard
### Educational AI-Based Vaccine Safety Analysis and Report Generation System

VaxiGuard is an educational AI project integrating Machine Learning, Retrieval-Augmented Generation (RAG), mathematical self-attention, and Generative AI.

It provides an interactive Streamlit dashboard to explore an educational dataset, inspect experimental model predictions, retrieve relevant passages from a guideline document, and generate structured AI-assisted reports.

> **Important Disclaimer:** VaxiGuard is strictly an educational demonstration. It is not a medical device and must not be used for diagnosis, treatment, vaccine eligibility decisions, dosage recommendations, or real-world clinical decisions. Consult qualified healthcare professionals and official medical guidance.

---

## Features

- Dataset inspection and missing-value analysis.
- Data cleaning using median and mode imputation.
- Exploratory Data Analysis and visualization.
- Logistic Regression and Random Forest classification.
- Model evaluation using accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.
- Mathematical self-attention demonstration using Query, Key, Value, and attention weights.
- Section-aware guideline processing and subsection-level RAG retrieval.
- BGE sentence embeddings and ChromaDB vector storage.
- Gemini-powered structured educational report generation.
- Pydantic validation and safety constraints.
- Interactive Streamlit dashboard.
- Automated testing using pytest.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas, NumPy | Data processing |
| Scikit-learn | Machine Learning |
| Matplotlib, Seaborn | Visualization |
| Sentence Transformers | Text embeddings |
| BAAI/bge-small-en-v1.5 | Embedding model |
| ChromaDB | Vector database |
| Google Gemini API | AI report generation |
| Pydantic | Report validation |
| Streamlit | Interactive dashboard |
| Pytest | Automated testing |
| Jupyter Notebook | Exploratory analysis |

---

## Project Architecture

```mermaid
flowchart TD
    A["Patient Dataset"] --> B["Inspection and Cleaning"]
    B --> C["Exploratory Data Analysis"]
    B --> D["ML Model Training"]
    D --> E["Demonstration Prediction"]

    F["Safety Guideline Document"] --> G["Section-Aware Processing"]
    G --> H["Parent Chunks and Subsection Passages"]
    H --> I["BGE Embeddings"]
    I --> J["ChromaDB"]
    J --> K["Relevant Passage Retrieval"]

    E --> L["Gemini Report Generation"]
    K --> L
    L --> M["Pydantic Validation"]
    M --> N["JSON and Markdown Reports"]

    E --> O["Streamlit Dashboard"]
    K --> O
    N --> O
```

---

## Project Structure

```text
VaxiGuard/
|
|-- app.py
|-- requirements.txt
|-- README.md
|-- .gitignore
|-- .env.example
|
|-- data/
|   |-- patient_records.csv
|   |-- patient_records_clean.csv
|   |-- mrna_safety_guidelines.txt
|
|-- notebooks/
|   |-- eda_analysis.ipynb
|
|-- src/
|   |-- inspect_data.py
|   |-- clean_data.py
|   |-- eda.py
|   |-- train_models.py
|   |-- self_attention.py
|   |-- dashboard_visualization.py
|   |-- rag_system.py
|   |-- test_rag.py
|   |-- report_schema.py
|   |-- llm_report.py
|   |-- report_generator.py
|
|-- tests/
|   |-- test_gemini_connection.py
|   |-- test_llm_retry.py
|   |-- test_report_generator.py
|
|-- outputs/
|   |-- evaluation/
|   |-- figures/
|   |-- model_metrics.json
|   |-- risk_model.joblib
|   |-- roc_data.csv
|   |-- attention_weights.npy
|   |-- attention_explanation.txt
|   |-- rag_test_results.csv
|   |-- latency_metrics.json
|   |-- reports/
|       |-- vaxiguard_report.json
|       |-- vaxiguard_report.md
```

Generated outputs and the local ChromaDB database are created during execution. The virtual environment and API secrets should not be committed.

---

## Dataset

The educational sample dataset contains 500 records and seven columns.

| Column | Description |
|---|---|
| Patient_ID | Sample record identifier |
| Age | Age value |
| Biomarker_Level | Sample biomarker measurement |
| Pre_Existing_Conditions | Sample condition category |
| Vaccine_Dose_mcg | Dataset dose field |
| Prior_Reaction_History | Recorded reaction category |
| Reaction_Score | Classification target |

### Data Cleaning

- Checks dataset structure and required columns.
- Identifies missing values.
- Applies median imputation to `Biomarker_Level`.
- Applies mode imputation to `Prior_Reaction_History`.
- Saves the cleaned dataset as `data/patient_records_clean.csv`.

### Exploratory Data Analysis

Generates:
- Age distribution chart.
- Class balance chart.
- Correlation heatmap.

---

## Module 1: Machine Learning

The project trains and evaluates:

1. Logistic Regression.
2. Random Forest Classifier.

### Workflow

1. Load the cleaned dataset.
2. Separate features and target.
3. Apply numerical scaling and categorical encoding.
4. Split the dataset into training and testing sets.
5. Train both classification algorithms.
6. Evaluate their performance.
7. Select a model using test-set F1-score.
8. Save the selected model and evaluation metrics.

Generated outputs:

- `outputs/risk_model.joblib`
- `outputs/model_metrics.json`
- `outputs/roc_data.csv`
- Confusion matrix figures under `outputs/figures/`

**Limitation:** The model output is an experimental classification result from an educational dataset. It is not a clinical risk assessment.

---

## Module 2: Self-Attention Demonstration

The self-attention module provides a simplified mathematical demonstration using RNA-like sequences.

Concepts demonstrated:

- Query (Q).
- Key (K).
- Value (V).
- Attention score calculation.
- Softmax normalization.
- Attention-weighted output.

Generated outputs:

- `outputs/attention_weights.npy`
- `outputs/attention_explanation.txt`
- `outputs/figures/attention_heatmap.png`

**Limitation:** The projection matrices and embeddings are randomly initialized for demonstration. They are not biologically trained and do not provide biological or clinical evidence.

---

## Module 3: Retrieval-Augmented Generation (RAG)

The RAG module retrieves relevant passages from `data/mrna_safety_guidelines.txt`.

### Workflow

1. Load the guideline document.
2. Identify sections and subsections.
3. Create parent chunks and individual subsection passages.
4. Generate embeddings using `BAAI/bge-small-en-v1.5`.
5. Store the content in ChromaDB.
6. Convert queries into embeddings.
7. Retrieve the three most relevant subsection passages.

### ChromaDB Collections

| Collection | Purpose |
|---|---|
| `vaxiguard_safety_guidelines` | Parent document chunks |
| `vaxiguard_guideline_passages` | Individual subsection passages used for retrieval |

The report generator uses the subsection collection.

### RAG Evaluation

The RAG testing module evaluates five queries against expected sections and subsections.

Previously recorded evaluation:
- Successful section retrieval tests: 5/5.
- Retrieved passages across tests: 15.
- Average retrieval latency: approximately 0.003 seconds in that evaluation run.
- Latency target: below 5 seconds.

Manual relevance review is also performed. Retrieval similarity is not a confidence score or proof of medical correctness.

Generated output:

`outputs/rag_test_results.csv`

---

## Module 4: Gemini AI Report Generation

The report generator combines:

- ML demonstration prediction.
- Retrieved RAG guideline passages.
- Google Gemini API.
- Pydantic report validation.

The report is saved in JSON and Markdown formats.

Generated outputs:

- `outputs/reports/vaxiguard_report.json`
- `outputs/reports/vaxiguard_report.md`
- `outputs/latency_metrics.json`

The report schema enforces educational safety constraints:

- Eligibility remains `False`.
- Recommended dose remains `0.0`.
- A required educational and non-clinical disclaimer is included.

The Gemini integration includes a retry mechanism for temporary generation failures.

A Google Gemini API key and internet connection are required.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd VaxiGuard
```

Replace the placeholder with your actual GitHub repository URL.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Configure Gemini API

Create a `.env` file in the project root.

Use `.env.example` as a reference:

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=your_supported_gemini_model
```

Use a model identifier supported by your Gemini API account.

Never upload or share your `.env` file or API key.

---

## Running the Project

Run commands from the project root with the virtual environment activated.

### Inspect dataset

```powershell
python -m src.inspect_data
```

### Clean dataset

```powershell
python -m src.clean_data
```

### Generate EDA visualizations

```powershell
python -m src.eda
```

### Train ML models

```powershell
python -m src.train_models
```

### Generate self-attention demonstration

```powershell
python -m src.self_attention
```

### Build or rebuild RAG database

```powershell
python -m src.rag_system
```

### Test RAG retrieval

```powershell
python -m src.test_rag
```

### Generate AI report

```powershell
python -m src.report_generator
```

### Launch Streamlit dashboard

```powershell
python -m streamlit run app.py
```

---

## Testing

The project includes automated tests for report generation and Gemini retry behavior.

The report-generation tests cover:

- Valid report acceptance.
- Rejection of non-zero recommended doses.
- Rejection of negative doses.
- Rejection of eligibility set to `True`.
- Required disclaimer validation.
- Rejection of unexpected fields.
- Safe fallback behavior.
- Gemini retry behavior.

The report and retry test files have passed 12 tests in the verified run.

Run the offline test files:

```powershell
python -m pytest tests/test_llm_retry.py tests/test_report_generator.py -v
```

The separate Gemini connection test requires a valid API key and internet access:

```powershell
python -m pytest tests/test_gemini_connection.py -v
```

RAG evaluation can be run separately:

```powershell
python -m src.test_rag
```

---

## Limitations

- The dataset is educational sample data, not clinical data.
- Missing prior-reaction history is handled using mode imputation.
- Model selection uses test-set F1-score, so the test set also influences model selection.
- The self-attention demonstration uses randomly initialized parameters.
- RAG quality depends on the source guideline text and retrieval configuration.
- Gemini-generated content may contain errors.
- The report uses a demonstration record, not an individual clinical assessment.
- The project must not be used to make medical decisions.

---

## Future Improvements

- Use larger, properly validated datasets for research experiments.
- Introduce cross-validation and a separate final test set.
- Expand RAG relevance evaluation and manual review.
- Improve application logging and error handling.
- Improve dashboard usability.
- Explore trained biological sequence models for research.

---

## Project Purpose

VaxiGuard demonstrates the integration of Machine Learning, Retrieval-Augmented Generation, vector databases, structured AI output, self-attention concepts, and interactive dashboards in an educational software project.

It is intended for learning and experimentation, not real-world medical use.

---

## License

This project is intended for educational and learning purposes.
