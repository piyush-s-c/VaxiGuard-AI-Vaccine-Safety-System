
# VaxiGuard
### Educational AI-Based Vaccine Safety Analysis and Report Generation System

VaxiGuard is an educational AI project that combines Machine Learning, Retrieval-Augmented Generation (RAG), a demonstration self-attention mechanism, and Generative AI to explore vaccine-safety-related data and generate structured reports.

The project provides an interactive Streamlit dashboard for exploring a sample dataset, viewing model predictions, retrieving information from a safety-guideline text file, and generating an AI-assisted report.

> **Important Disclaimer:** VaxiGuard is strictly an educational demonstration. It is not a medical device and must not be used for diagnosis, treatment, vaccine eligibility decisions, dosage recommendations, or real-world clinical decisions. Always consult qualified healthcare professionals and official medical guidance.

---

## Features

- **Data Inspection:** Examines the dataset, its columns, missing values, and distributions.
- **Data Cleaning:** Handles missing values using median and mode imputation.
- **Exploratory Data Analysis:** Generates visualizations to understand the dataset.
- **Machine Learning:** Trains Logistic Regression and Random Forest classification models.
- **Model Evaluation:** Calculates accuracy, precision, recall, F1-score, confusion matrix, and ROC-AUC.
- **Self-Attention Demonstration:** Shows how query, key, value, and attention weights work mathematically.
- **Retrieval-Augmented Generation:** Uses SentenceTransformers and ChromaDB to retrieve relevant guideline passages.
- **Gemini AI Integration:** Generates a structured educational report using retrieved passages and an ML prediction.
- **Pydantic Validation:** Validates the generated report structure and safety constraints.
- **Streamlit Dashboard:** Brings the main project features together in an interactive interface.
- **Automated Testing:** Uses pytest to test report validation and Gemini connectivity.

---

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data handling and cleaning |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Matplotlib | Data visualization |
| Seaborn | Statistical visualization |
| SentenceTransformers | Text embeddings |
| ChromaDB | Vector database |
| Google Gemini API | AI report generation |
| Pydantic | Structured output validation |
| Streamlit | Interactive dashboard |
| Pytest | Automated testing |
| Jupyter Notebook | Exploratory analysis |

---

## Project Architecture

```mermaid
flowchart TD
    A["Input Dataset"] --> B["Data Inspection"]
    B --> C["Data Cleaning"]
    C --> D["Exploratory Data Analysis"]
    C --> E["Machine Learning"]
    E --> F["Model Prediction"]
    G["Safety Guideline Text"] --> H["Text Processing and Chunking"]
    H --> I["SentenceTransformers Embeddings"]
    I --> J["ChromaDB Vector Database"]
    J --> K["Relevant Guideline Retrieval"]
    F --> L["Gemini AI Report Generation"]
    K --> L
    L --> M["Pydantic Validation"]
    M --> N["JSON and Markdown Reports"]
    F --> O["Streamlit Dashboard"]
    K --> O
    N --> O
```

---

## Project Structure

```text
VaxiGuard/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── data/
│   ├── patient_records.csv
│   ├── patient_records_clean.csv
│   └── mrna_safety_guidelines.txt
│
├── notebooks/
│   └── eda_analysis.ipynb
│
├── src/
│   ├── inspect_data.py
│   ├── clean_data.py
│   ├── eda.py
│   ├── train_models.py
│   ├── self_attention.py
│   ├── rag_system.py
│   ├── test_rag.py
│   ├── report_schema.py
│   ├── llm_report.py
│   ├── report_generator.py
│   └── report_generator_backup.py
│
├── tests/
│   ├── test_gemini_connection.py
│   └── test_report_generator.py
│
└── outputs/
    ├── model_metrics.json
    ├── risk_model.joblib
    ├── roc_data.csv
    ├── attention_weights.npy
    ├── attention_explanation.txt
    ├── rag_test_results.csv
    ├── figures/
    │   ├── age_distribution.png
    │   ├── class_balance.png
    │   ├── correlation_heatmap.png
    │   └── attention_heatmap.png
    └── reports/
        ├── vaxiguard_report.json
        └── vaxiguard_report.md
```

The ChromaDB database is generated locally and is not included in the repository. The virtual environment, API secrets, and temporary cache files are also excluded.

---

## Dataset

The project uses an educational sample dataset containing 500 records and seven columns:

| Column | Description |
|---|---|
| Patient_ID | Record identifier |
| Age | Age value |
| Biomarker_Level | Sample biomarker measurement |
| Pre_Existing_Conditions | Sample condition category |
| Vaccine_Dose_mcg | Dataset dose field |
| Prior_Reaction_History | Recorded prior reaction category |
| Reaction_Score | Classification target |

### Data Cleaning

- Checks the required dataset columns.
- Identifies missing values.
- Uses median imputation for `Biomarker_Level`.
- Uses mode imputation for `Prior_Reaction_History`.
- Saves the cleaned dataset as `data/patient_records_clean.csv`.

### Exploratory Data Analysis

The project generates:
- Age distribution chart
- Class balance chart
- Correlation heatmap

---

## Machine Learning

Two classification algorithms are trained:

1. Logistic Regression
2. Random Forest Classifier

### Model Workflow

1. Load the cleaned dataset.
2. Separate input features and target.
3. Apply numerical scaling and categorical encoding.
4. Split the dataset into training and testing sets.
5. Train both classification models.
6. Evaluate model performance.
7. Select a model based on test-set F1-score.
8. Save the selected model and evaluation results.

Generated files:

- `outputs/risk_model.joblib`
- `outputs/model_metrics.json`
- `outputs/roc_data.csv`

The model output is a classification result from this sample dataset. It is not a real-world patient risk assessment.

---

## Self-Attention Demonstration

The project includes a simplified mathematical self-attention demonstration using RNA-like sequences.

It illustrates:

- Query (Q)
- Key (K)
- Value (V)
- Attention score calculation
- Softmax normalization
- Attention-weighted output

Generated files:

- `outputs/attention_weights.npy`
- `outputs/figures/attention_heatmap.png`
- `outputs/attention_explanation.txt`

**Limitation:** The embeddings and projection matrices are randomly initialized for demonstration. They are not biologically trained and do not provide biological or clinical evidence.

---

## Retrieval-Augmented Generation (RAG)

The RAG module retrieves relevant passages from the project's educational safety-guideline text file.

### RAG Workflow

1. Load the guideline text.
2. Split the text into sections and smaller chunks.
3. Generate embeddings using `sentence-transformers/all-MiniLM-L6-v2`.
4. Store embeddings in ChromaDB.
5. Convert a user query into an embedding.
6. Retrieve relevant guideline passages.

The vector database uses the collection:

`vaxiguard_safety_guidelines`

Generated evaluation file:

`outputs/rag_test_results.csv`

Retrieval distance is a similarity-search measurement, not a confidence score or proof that retrieved information is medically correct.

---

## Gemini AI Report Generation

The report-generation module combines:

- The selected ML model's classification output
- Relevant passages retrieved through RAG
- Google Gemini API
- Pydantic validation

The report is generated in structured JSON format and also saved as Markdown.

Generated files:

- `outputs/reports/vaxiguard_report.json`
- `outputs/reports/vaxiguard_report.md`

The report schema enforces educational safety constraints, including no vaccine eligibility determination and no recommended dose.

A Google Gemini API key and internet connection are required for AI report generation.

---

## Installation and Setup

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd VaxiGuard
```

Replace `YOUR_GITHUB_REPOSITORY_URL` with your repository URL.

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

For Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Configure the Gemini API

Create a file named `.env` in the project root.

Add the following configuration:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
GEMINI_MODEL=gemini-3.8-flash
```

Replace the placeholder with your own API key.

**Never upload `.env` or share your API key publicly.** The `.env` file is excluded through `.gitignore`.

---

## Running the Project

Run these commands from the project root with the virtual environment activated.

### Inspect the dataset

```bash
python -m src.inspect_data
```

### Clean the dataset

```bash
python -m src.clean_data
```

### Generate EDA visualizations

```bash
python -m src.eda
```

### Train the Machine Learning models

```bash
python -m src.train_models
```

### Build or rebuild the RAG database

```bash
python -m src.rag_system
```

**Note:** Running this command rebuilds the ChromaDB collection. It deletes and recreates the existing collection before storing the guideline chunks again.

### Test RAG retrieval

```bash
python -m src.test_rag
```

### Generate the AI report

```bash
python -m src.report_generator
```

### Launch the Streamlit dashboard

```bash
streamlit run app.py
```

### Run automated tests

```bash
python -m pytest -v
```

---

## Testing

The project includes automated tests for report validation and Gemini API connectivity.

The report validation tests check:

- Valid report acceptance
- Rejection of non-zero recommended doses
- Rejection of negative doses
- Rejection of eligibility set to true
- Required disclaimer validation
- Rejection of unexpected fields
- Retry behavior
- Educational disclaimer requirements

Run the report validation tests:

```bash
python -m pytest tests/test_report_generator.py -v
```

The Gemini connection test requires a valid API key and internet access.

---

## Limitations

- The dataset is an educational sample and should not be treated as real clinical data.
- The dataset contains a substantial amount of missing prior-reaction history, which is handled using mode imputation.
- The selected ML model is chosen using test-set F1-score; therefore, the test set is also involved in model selection.
- The self-attention demonstration uses randomly initialized parameters and is not biologically trained.
- RAG retrieval depends on the content and quality of the supplied guideline text.
- Gemini-generated reports may contain errors and must not be treated as medical advice.
- Report generation uses a demonstration dataset record rather than an individual clinical assessment.
- The Gemini report-generation feature requires an API key and internet access.

---

## Future Improvements

- Use larger and properly validated datasets for research experiments.
- Introduce cross-validation and a separate final test set for model evaluation.
- Improve RAG retrieval evaluation and add more comprehensive relevance testing.
- Add more detailed logging and error handling.
- Improve dashboard usability and reporting.
- Explore trained biological sequence models for research purposes.

---

## Project Purpose

VaxiGuard demonstrates how Machine Learning, Retrieval-Augmented Generation, vector databases, structured AI output, and interactive dashboards can be integrated into one educational software project.

It is intended for learning and experimentation, not real-world medical use.

---

## License

This project is intended for educational and learning purposes.
