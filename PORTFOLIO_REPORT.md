# VaxiGuard — Final Portfolio Report

**Educational AI-Based Vaccine Safety Analysis and Report Generation System**

**Project Report | December 2026**

> **IMPORTANT DISCLAIMER:** VaxiGuard is strictly an educational demonstration. It is not a medical device and must not be used for diagnosis, treatment, vaccine eligibility decisions, dosage recommendations, or real-world clinical decisions. Consult qualified healthcare professionals and official medical guidance.

---

## 1. Executive Summary

VaxiGuard is an educational AI project that demonstrates the integration of Machine Learning (ML), mathematical self-attention, Retrieval-Augmented Generation (RAG), Generative AI, and interactive dashboard visualization.

The project combines five major modules:

1. Machine Learning classification.
2. Mathematical self-attention demonstration.
3. Guideline retrieval using RAG.
4. Structured AI report generation.
5. Interactive dashboard and performance visualization.

The ML module compares Logistic Regression and Random Forest using an educational dataset containing 500 records and seven columns. The self-attention module demonstrates Query, Key, and Value transformations. The RAG module retrieves relevant passages from an mRNA safety-guideline document using BGE embeddings and ChromaDB. The report-generation module combines ML predictions and retrieved passages with Gemini AI and validates the generated response using Pydantic.

### Main Project Results

- Cleaned dataset: 500 rows × 7 columns.
- Missing values after cleaning: 0.
- Selected ML model: Logistic Regression.
- Logistic Regression F1-score: 68.09%.
- Logistic Regression ROC-AUC: 0.7899.
- Self-attention matrix: 10 × 10 for the verified test sequence.
- RAG section retrieval: 5/5 successful matches.
- RAG retrieved passages: 15 across five queries.
- Automated report and retry tests: 12 passed.
- Dashboard resolution: 3778 × 1185 pixels at approximately 200 DPI.

The project demonstrates AI software integration and experimentation. It does not provide clinical evidence or a clinically validated vaccine-safety system.

---

## 2. System Architecture

VaxiGuard uses two main information pipelines.

The first pipeline processes the educational patient dataset through cleaning, EDA, ML training, and prediction.

The second pipeline processes the safety-guideline document through section-aware parsing, chunking, embedding generation, and vector storage.

The ML prediction and retrieved guideline passages are then supplied to Gemini report generation. Pydantic validates the generated report before it is saved in JSON and Markdown formats.

### Architecture Diagram

```mermaid
flowchart TD
    A["Educational Patient Dataset"] --> B["Data Inspection and Cleaning"]
    B --> C["Exploratory Data Analysis"]
    B --> D["ML Model Training"]
    D --> E["Demonstration Prediction"]

    F["Safety Guideline Document"] --> G["Section-Aware Processing"]
    G --> H["Parent Chunks and Subsection Passages"]
    H --> I["BGE Embeddings"]
    I --> J["ChromaDB"]
    J --> K["Relevant Passage Retrieval"]

    E --> L["Gemini AI Report Generation"]
    K --> L
    L --> M["Pydantic Validation"]
    M --> N["JSON and Markdown Reports"]

    E --> O["Streamlit Dashboard"]
    K --> O
    N --> O
```

### Technology Stack

| Technology             | Purpose                      |
| ---------------------- | ---------------------------- |
| Python                 | Main programming language    |
| Pandas and NumPy       | Data processing              |
| Scikit-learn           | Machine Learning             |
| Matplotlib and Seaborn | Visualization                |
| Sentence Transformers  | Text embeddings              |
| BAAI/bge-small-en-v1.5 | Embedding model              |
| ChromaDB               | Vector database              |
| Google Gemini API      | AI report generation         |
| Pydantic               | Structured report validation |
| Streamlit              | Interactive dashboard        |
| Pytest                 | Automated testing            |
| Jupyter Notebook       | Exploratory analysis         |

---

## 3. Module 1 — Machine Learning

### Dataset Description

The educational dataset contains 500 records and seven columns:

1. Patient_ID
2. Age
3. Biomarker_Level
4. Pre_Existing_Conditions
5. Vaccine_Dose_mcg
6. Prior_Reaction_History
7. Reaction_Score

The target variable for classification is `Reaction_Score`.

### Data Cleaning

The cleaning process includes:

- Dataset structure inspection.
- Missing-value identification.
- Median imputation for Biomarker_Level.
- Mode imputation for Prior_Reaction_History.
- Saving the cleaned dataset.

The cleaned dataset is stored at:

`data/patient_records_clean.csv`

Verified result:

- Dataset shape: 500 × 7.
- Missing values: 0.

### Exploratory Data Analysis

The EDA notebook generates:

- Age distribution chart.
- Class balance chart.
- Correlation heatmap.

The notebook is available at:

`notebooks/eda_analysis.ipynb`

It contains eight code cells and nine Markdown cells. All eight code cells have saved outputs.

### Model Training

Two classification algorithms were trained:

1. Logistic Regression.
2. Random Forest Classifier.

The models were compared using accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.

### Model Comparison

| Metric    | Logistic Regression | Random Forest |
| --------- | ------------------: | ------------: |
| Accuracy  |              70.00% |        66.00% |
| Precision |              71.11% |        65.31% |
| Recall    |              65.31% |        65.31% |
| F1-score  |              68.09% |        65.31% |
| ROC-AUC   |              0.7899 |        0.7345 |

### Selected Model

Logistic Regression was selected because it achieved the higher F1-score and ROC-AUC in the recorded evaluation.

Its confusion matrix was:

```text
[[38, 13],
 [17, 32]]
```

The Random Forest confusion matrix was:

```text
[[34, 17],
 [17, 32]]
```

### Interpretation

Logistic Regression performed better than Random Forest on the recorded test-set comparison. Its F1-score was 68.09%, compared with 65.31% for Random Forest.

These results describe only the educational sample dataset and experimental evaluation. They do not establish clinical usefulness or real-world prediction accuracy.

### Generated Outputs

- `outputs/risk_model.joblib`
- `outputs/model_metrics.json`
- `outputs/roc_data.csv`
- Confusion matrix figures under `outputs/figures/`

---

## 4. Module 2 — Mathematical Self-Attention

The self-attention module demonstrates the mathematical working of attention mechanisms using an RNA-like sequence.

### Concepts Implemented

- Query (Q).
- Key (K).
- Value (V).
- Attention score calculation.
- Scaled dot-product attention.
- Softmax normalization.
- Attention-weighted output.

### Execution Results

For the verified default sequence:

`AUGCUAGCAU`

The output dimensions were:

| Component        | Shape   |
| ---------------- | ------- |
| Input embeddings | 10 × 4  |
| Query matrix     | 10 × 4  |
| Key matrix       | 10 × 4  |
| Value matrix     | 10 × 4  |
| Attention matrix | 10 × 10 |

The attention matrix passed validation. Each row summed to approximately 1 after softmax normalization.

### Visualization

The attention heatmap is saved at:

`outputs/figures/attention_heatmap.png`

The attention explanation is saved at:

`outputs/attention_explanation.txt`

The explanation contains 196 words, within the required 150–250-word range.

### Interpretation

The heatmap demonstrates how each query position distributes attention across key positions.

This module helps explain the mathematical mechanism of self-attention.

### Limitation

The embeddings and projection matrices are randomly initialized for demonstration. They are not biologically trained and do not provide biological or clinical evidence.

---

## 5. Module 3 — Retrieval-Augmented Generation (RAG)

### Overview

The RAG module retrieves relevant passages from:

`data/mrna_safety_guidelines.txt`

The system uses section-aware processing to organize the source document into parent chunks and subsection-level passages.

### RAG Workflow

1. Load the guideline document.
2. Identify sections and subsections.
3. Generate parent chunks.
4. Create subsection passages.
5. Generate embeddings.
6. Store embeddings in ChromaDB.
7. Convert user queries into embeddings.
8. Retrieve the three most relevant passages.

### Embedding Model

`BAAI/bge-small-en-v1.5`

### ChromaDB Collections

| Collection                     | Purpose                        |
| ------------------------------ | ------------------------------ |
| `vaxiguard_safety_guidelines`  | Parent document chunks         |
| `vaxiguard_guideline_passages` | Individual subsection passages |

The parent chunk configuration uses a target of approximately 300–500 tokens with 50-token overlap.

The recorded database contained:

- 3 parent chunks.
- 12 subsection passages.

### RAG Evaluation

Five test queries were evaluated against expected guideline sections and subsections.

| Evaluation                             |          Result |
| -------------------------------------- | --------------: |
| Total test queries                     |               5 |
| Expected top-level section matches     |             5/5 |
| Expected top-ranked subsection matches |             3/5 |
| Total retrieved passages               |              15 |
| Average retrieval latency              |  0.0027 seconds |
| Latency target                         | Below 5 seconds |

The automated retrieval tests passed.

A manual relevance review was also performed. All five top-ranked passages were judged directly relevant to their respective queries.

Some lower-ranked passages were less directly relevant, particularly for the observation query.

### Interpretation

The RAG system successfully retrieved the expected broad guideline section for all five test queries in the recorded evaluation.

However, the lower subsection-match result shows that retrieval quality can still be improved.

Retrieval similarity is not a confidence score or proof of medical correctness.

### Generated Output

`outputs/rag_test_results.csv`

The manual review is stored under:

`outputs/evaluation/`

---

## 6. Module 4 — Gemini AI Report Generation

### Overview

The report-generation module combines:

- ML demonstration prediction.
- Retrieved RAG guideline passages.
- Google Gemini API.
- Pydantic report validation.

The generated response is validated before being saved.

### Report Generation Workflow

1. Load the saved ML model.
2. Generate an educational prediction.
3. Connect to the ChromaDB collection.
4. Retrieve relevant guideline passages.
5. Send the prediction and retrieved context to Gemini.
6. Generate a structured response.
7. Validate the response using Pydantic.
8. Save the report in JSON and Markdown formats.

### Safety Constraints

The report schema enforces:

- `Eligible_For_Vaccine = false`
- `Recommended_Dose_mg = 0.0`
- Required educational disclaimer.
- Rejection of invalid report fields.
- Rejection of unexpected fields.

These are conservative software guardrails for an educational demonstration, not clinical decisions.

### Retry Mechanism

The Gemini integration includes a retry mechanism for temporary generation failures.

During the verified execution, the first attempt returned a temporary `503 UNAVAILABLE` response. The system retried once and subsequently generated a response that passed Pydantic validation.

### Example Generated Report Results

| Field              | Recorded value |
| ------------------ | -------------- |
| Eligibility        | False          |
| Recommended dose   | 0.0 mg         |
| Reasoning steps    | 4              |
| Warning references | 3              |
| JSON report        | Generated      |
| Markdown report    | Generated      |
| Disclaimer         | Present        |

The generated report included references to:

- Absolute Contraindications.
- Precautions Requiring Secondary Review.
- Standard Warnings.

### Generated Files

- `outputs/reports/vaxiguard_report.json`
- `outputs/reports/vaxiguard_report.md`
- `outputs/latency_metrics.json`

### Testing

The report-generation tests cover:

- Valid report acceptance.
- Non-zero dose rejection.
- Negative dose rejection.
- Eligibility set to true rejection.
- Disclaimer validation.
- Unexpected field rejection.
- Safe fallback behavior.
- Gemini retry behavior.

The verified offline test run completed with 12 passed tests.

---

## 7. Module 5 — Dashboard and Performance Analysis

### Streamlit Dashboard

The project provides an interactive Streamlit dashboard with the following sections:

1. Patient Risk Analysis.
2. Educational ML Prediction.
3. Report Generation.
4. Visualizations.

The dashboard allows users to explore educational predictions, guideline retrieval, reports, and saved visualizations.

### Combined Dashboard

The combined dashboard contains exactly three panels.

**Panel 1: ML Model ROC Curve**

Displays the ROC curves of the trained machine-learning models using saved ROC data.

**Panel 2: Self-Attention Heatmap**

Displays the saved attention-weight matrix.

**Panel 3: Module Latency Comparison**

Compares the execution time of:

- ML Prediction.
- RAG Retrieval.
- Gemini Generation.

### Dashboard Verification

| Property         | Verified result                 |
| ---------------- | ------------------------------- |
| Number of panels | 3                               |
| Image dimensions | 3778 × 1185 pixels              |
| DPI metadata     | Approximately 200               |
| Required DPI     | Minimum 150                     |
| Saved image      | `outputs/figures/dashboard.png` |

The saved dashboard meets the resolution requirement.

### Recorded Latency Results

One verified report-generation execution recorded:

| Stage             |     Execution Time |
| ----------------- | -----------------: |
| ML Prediction     |   0.059955 seconds |
| RAG Retrieval     |   0.020406 seconds |
| Gemini Generation | 143.366422 seconds |
| Total             | 154.490763 seconds |

Gemini generation time can vary depending on API response time, network conditions, and service availability. These figures represent one execution, not guaranteed benchmarks.

---

## 8. Limitations and Future Improvements

### Limitations

**1. Educational Dataset**

The dataset contains sample educational records, not real clinical data. Model performance cannot be generalized to real patients.

**2. Model Evaluation**

Model selection uses test-set F1-score, meaning the test set also influences model selection. A separate untouched test set would provide a stronger evaluation.

**3. Simplified Self-Attention**

The attention demonstration uses randomly initialized parameters and is not a trained biological sequence model.

**4. Limited RAG Evaluation**

The RAG system was evaluated using five test queries. A larger evaluation dataset would provide a more comprehensive assessment of retrieval relevance.

**5. Generative AI Limitations**

Gemini-generated content may contain errors. Pydantic validates the structure and configured constraints but cannot guarantee the truth of every generated statement.

**6. Source Document Limitations**

RAG performance depends on the supplied guideline text, chunking configuration, and embedding model. The source is an educational reference, not a substitute for official medical guidance.

**7. Demonstration-Only Reports**

The generated report uses a demonstration record and conservative fixed values. It must not be interpreted as an individual clinical assessment.

### Future Improvements

- Use larger and properly validated datasets for research experiments.
- Introduce cross-validation and a separate final test set.
- Expand RAG testing with more queries and manual relevance assessments.
- Improve application logging and error handling.
- Improve dashboard usability.
- Explore properly trained biological sequence models within an appropriate research framework.

---

## 9. Reproduction Instructions and Project Submission

### Environment Setup

Create and activate a Python virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Gemini API Configuration

Create a `.env` file in the project root using `.env.example` as a reference.

```env
GOOGLE_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=your_supported_gemini_model
```

Use a model identifier supported by your Gemini API account.

Never upload or share the `.env` file or API key.

### Run Project Modules

Run the following commands from the project root with the virtual environment activated.

**1. Inspect dataset**

```powershell
python -m src.inspect_data
```

**2. Clean dataset**

```powershell
python -m src.clean_data
```

**3. Generate EDA visualizations**

```powershell
python -m src.eda
```

**4. Train ML models**

```powershell
python -m src.train_models
```

**5. Run self-attention demonstration**

```powershell
python -m src.self_attention
```

**6. Build or rebuild RAG database**

```powershell
python -m src.rag_system
```

**7. Test RAG retrieval**

```powershell
python -m src.test_rag
```

**8. Generate AI report**

```powershell
python -m src.report_generator
```

**9. Launch Streamlit dashboard**

```powershell
python -m streamlit run app.py
```

### Run Automated Tests

Run offline report-generation and retry tests:

```powershell
python -m pytest tests/test_llm_retry.py tests/test_report_generator.py -v
```

The separate Gemini connection test requires a valid API key and internet access:

```powershell
python -m pytest tests/test_gemini_connection.py -v
```

### Important Project Artifacts

| Artifact                  | Location                                |
| ------------------------- | --------------------------------------- |
| Original dataset          | `data/patient_records.csv`              |
| Cleaned dataset           | `data/patient_records_clean.csv`        |
| Safety guideline          | `data/mrna_safety_guidelines.txt`       |
| EDA notebook              | `notebooks/eda_analysis.ipynb`          |
| Trained model             | `outputs/risk_model.joblib`             |
| Model metrics             | `outputs/model_metrics.json`            |
| ROC data                  | `outputs/roc_data.csv`                  |
| Attention weights         | `outputs/attention_weights.npy`         |
| Attention explanation     | `outputs/attention_explanation.txt`     |
| RAG evaluation            | `outputs/rag_test_results.csv`          |
| Generated JSON report     | `outputs/reports/vaxiguard_report.json` |
| Generated Markdown report | `outputs/reports/vaxiguard_report.md`   |
| Latency metrics           | `outputs/latency_metrics.json`          |
| Dashboard image           | `outputs/figures/dashboard.png`         |

### Final Submission Checklist

- [x] Dataset inspection and cleaning.
- [x] Cleaned dataset with zero missing values.
- [x] EDA notebook and visualizations.
- [x] Logistic Regression and Random Forest training.
- [x] Model comparison and evaluation.
- [x] Saved trained model and metrics.
- [x] Self-attention implementation.
- [x] Attention heatmap and explanation.
- [x] RAG implementation and ChromaDB persistence.
- [x] Five-query RAG evaluation.
- [x] Manual relevance review.
- [x] Gemini report generation.
- [x] Pydantic validation and retry mechanism.
- [x] JSON and Markdown reports.
- [x] Automated report-generation tests.
- [x] Three-panel dashboard at 200 DPI.
- [x] README and dependency documentation.
- [x] `.env` and `.gitignore` secret-handling configuration.
- [x] Add final portfolio report to the repository.
- [x] Replace the README placeholder GitHub URL after configuring the remote repository.
- [x] Perform final repository and secret checks before publishing.

---

## Conclusion

VaxiGuard demonstrates the integration of Machine Learning, mathematical self-attention, Retrieval-Augmented Generation, structured Generative AI, Pydantic validation, automated testing, and interactive dashboard visualization.

The project includes saved experimental results, evaluation artifacts, generated reports, and explicit educational safety constraints.

Its purpose is to demonstrate AI development concepts and software integration. It is not clinically validated and must not be used for real-world medical decisions.
