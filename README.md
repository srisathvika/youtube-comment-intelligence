# YouTube Comment Intelligence

**A multi-agent AI system for sentiment analysis, topic discovery, and audience insight generation.**

YouTube Comment Intelligence transforms a collection of YouTube comments into structured audience insights. A LangGraph `StateGraph` coordinates four specialist agents, while a Streamlit application provides the interface for uploading comment data, reviewing analysis, exploring individual predictions, and downloading results.

The system combines supervised sentiment classification, unsupervised topic modelling, and rule-based audience reporting. It is designed as a decision-support tool: analysts should review uncertain predictions and interpret aggregate findings in context.

## Key features

- **Four-agent workflow:** separates data preparation, sentiment analysis, topic discovery, and reporting.
- **Sentiment classification:** predicts negative, neutral, or positive sentiment using TF-IDF features and Logistic Regression.
- **Topic discovery:** uses TF-IDF and Non-negative Matrix Factorisation (NMF) to identify recurring discussion themes.
- **Confidence-aware review:** flags sentiment predictions below a configurable confidence threshold for human inspection.
- **Audience reporting:** combines sentiment and topic evidence into summaries and recommendations.
- **Interactive dashboard:** upload CSV comments, inspect sentiment and topic results, explore comments, and download CSV/JSON artefacts.
- **Inspectable workflow:** LangGraph carries shared state between agents and coordinates execution and output generation.

## Architecture and workflow

The application follows this sequence:

```text
CSV upload in Streamlit
        |
        v
LangGraph coordinator (shared workflow state)
        |
        v
Agent 1: Data Collection & Preprocessing
        |
        v
Agent 2: Sentiment Analysis
        |
        v
Topic-input preparation (coordinator operation)
        |
        v
Agent 3: Topic Analysis
        |
        v
Agent 4: Decision & Reporting
        |
        v
Save CSV / JSON artefacts
        |
        v
Streamlit dashboard and downloads
```

### The four agents

| Agent | Responsibility | Main output |
|---|---|---|
| **Agent 1 – Data Collection and Preprocessing** | Validates the uploaded CSV, identifies the comment-text field, handles unusable records, and prepares cleaned text while retaining the original comments. | Validated records and cleaned text. |
| **Agent 2 – Sentiment Analysis** | Loads the saved TF-IDF vectorizer and Logistic Regression classifier, predicts three sentiment classes, and obtains class probabilities. | Sentiment labels, class probabilities, and confidence scores. |
| **Agent 3 – Topic Analysis** | Applies TF-IDF and NMF to usable unique comments to identify recurring terms, topic assignments, keywords, and representative comments. | Topic assignments and topic summaries. |
| **Agent 4 – Decision and Reporting** | Combines sentiment and topic evidence, calculates aggregate summaries, and applies confidence/topic-support rules. | Audience insights, recommendations, and review information. |

LangGraph is the workflow control layer. It executes agent nodes, carries shared state, manages transitions and execution status, and coordinates output saving. Topic-input preparation is performed by the coordinator between Agents 2 and 3.

## Technology stack

| Area | Technologies |
|---|---|
| Language | Python 3.12.10 |
| Workflow orchestration | LangGraph `StateGraph` |
| Interface | Streamlit |
| Text representation | Scikit-learn TF-IDF vectorization |
| Sentiment model | Scikit-learn Logistic Regression |
| Topic modelling | Scikit-learn NMF |
| Data processing | Pandas, NumPy |
| Model persistence | Joblib |
| Input and outputs | CSV and JSON |

> **Implementation note:** The submitted project report describes a multi-agent NLP application built with traditional machine-learning methods (TF-IDF, Logistic Regression and NMF). It does not document an LLM being used to generate the agent outputs. LangGraph coordinates the workflow; it does not, by itself, mean the agents are LLM-powered.

## Dataset

The project uses the [Arshia82sbn YouTube sentiment dataset on Hugging Face](https://huggingface.co/datasets/Arshia82sbn/youtube-sentiment-dataset).

According to the project report:

- The initial CSV contained approximately **1,484,959 rows** and eight fields.
- Approximately **1,032,225** records were labelled.
- After text normalisation, removal of empty records, and duplicate handling, the labelled modelling corpus contained **984,516 records**.
- A stratified split with `random_state=42` was used:

| Partition | Records | Use |
|---|---:|---|
| Training | 689,161 (70%) | A balanced sample of 600,000 records (200,000 per class) was used for model fitting. |
| Validation | 147,677 (15%) | A balanced sample of 30,000 records (10,000 per class) was used for model selection. |
| Held-out test | 147,678 (15%) | Reserved for final evaluation and the recorded end-to-end demonstration. |

The complete held-out test set was kept separate from model selection. The application accepts a CSV containing comment text; Agent 1 identifies the comment-text field and validates the input.

## Sentiment model

The sentiment classifier uses a TF-IDF representation followed by Logistic Regression.

| Setting | Value |
|---|---|
| Vectorizer | TF-IDF |
| N-grams | Unigrams and bigrams `(1, 2)` |
| Maximum features | 50,000 |
| `min_df` / `max_df` | `2` / `0.95` |
| Sublinear term frequency | `True` |
| Classifier | Logistic Regression |
| Regularisation `C` | `0.5` |
| Solver | `lbfgs` |
| Maximum iterations | `300` |
| Random state | `42` |

The vectorizer was fitted on the training data and reused for validation, testing, and inference. The fitted artefacts are persisted with Joblib:

```text
models/tfidf_vectorizer.joblib
models/logistic_regression_sentiment.joblib
```

The validation sample compared `C` values of 0.5, 1.0, and 2.0; `C=0.5` was selected.

## Evaluation results

### Held-out sentiment classification

On the full **147,678-record** held-out test set, the model achieved:

| Metric | Result |
|---|---:|
| Accuracy | **69.73%** |
| Macro precision | **70.03%** |
| Macro recall | **69.71%** |
| Macro F1-score | **69.81%** |

Per-class results:

| Sentiment | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Negative | 0.70 | 0.71 | 0.70 | 50,811 |
| Neutral | 0.63 | 0.67 | 0.65 | 48,566 |
| Positive | 0.77 | 0.71 | 0.74 | 48,301 |

Neutral comments were the most difficult class to classify. Informal language, limited context, sarcasm, slang, emojis, spelling variation, and overlapping expressions can affect word-frequency-based sentiment predictions.

### Recorded end-to-end run

The integrated workflow was demonstrated on the 147,678-comment test collection:

| Measure | Recorded result |
|---|---:|
| Input records retained | 147,678 |
| Sentiment predictions | 147,678 |
| Negative / Neutral / Positive predictions | 51,891 / 51,132 / 44,655 |
| Mean sentiment confidence | 0.6737 |
| Low-confidence predictions (below 0.55) | 44,225 (29.95%) |
| Topics discovered | 3 |
| Topic assignments | 140,751 |
| Unassigned to a topic | 6,927 |
| Topic-level review flags | 0 |

The low-confidence threshold was **0.55**. A low-confidence flag indicates that a prediction should be inspected; it does not prove that the prediction is incorrect. Topic assignment is reported separately because the topic model operates on the usable unique-comment subset.

## Dashboard

The Streamlit dashboard provides four main views:

1. **Sentiment Overview** – predicted sentiment distribution and confidence information.
2. **Topic Analysis** – discovered topics, keywords, and representative comments.
3. **Comment Explorer** – comment-level predictions, confidence values, review indicators, and filters.
4. **Audience Insights** – reporting-agent summaries and recommendations.

The interface also shows the uploaded file and agent sequence. Comment, topic, and JSON results can be downloaded.

## Project structure

The following reflects the main source files and folders used by the project. Runtime data, generated outputs, and fitted model files may be created locally and are not necessarily included in the source repository.

```text
youtube-comment-intelligence/
├── agents/
│   ├── __init__.py
│   ├── data_collection_agent.py
│   ├── decision_reporting_agent.py
│   ├── sentiment_analysis_agent.py
│   └── topic_analysis_agent.py
├── notebooks/
│   ├── 01_dataset_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── 04_agent_testing.ipynb
├── app.py
├── main.py
├── langgraph_coordinator.py
├── download_dataset.py
├── requirements.txt
├── models/                 # fitted Joblib artefacts required for inference
├── data/                   # local input / processed data
└── outputs/                # generated CSV and JSON run artefacts
```

## Setup and installation

The development environment recorded in the project report was macOS 26.7.2 (Apple Silicon), Python 3.12.10, Pandas 2.3.3, NumPy 2.0.2, Scikit-learn 1.6.1, LangGraph 1.2.20, and Joblib 1.5.3.

### 1. Clone the repository

```bash
git clone https://github.com/srisathvika/youtube-comment-intelligence.git
cd youtube-comment-intelligence
```


### 2. Create and activate a virtual environment

```bash
python3.12 -m venv langgraph_env
source langgraph_env/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Prepare the data and model artefacts

The sentiment inference workflow requires the fitted Joblib files at:

```text
models/tfidf_vectorizer.joblib
models/logistic_regression_sentiment.joblib
```

Use the project notebooks to inspect and prepare the dataset and train/test the models. The source dataset is available from the Hugging Face link in the [Dataset](#dataset) section. Ensure the required model artefacts and input CSV are available locally before running inference. The report does not specify a single automated download-and-training command for preparing all runtime files.

## Running the application

From the activated virtual environment, run:

```bash
python -m streamlit run app.py
```

Streamlit will start the local application. Upload a CSV containing comment text through the interface and start the analysis.

### Running the LangGraph workflow directly

The coordinator can also be run from the terminal with an input CSV and output directory:

```bash
python langgraph_coordinator.py data/processed/test.csv --output-dir outputs/langgraph_test
```

Change the input path to the CSV you want to analyse.

## Generated outputs

A workflow run saves the following artefacts in the selected output directory:

| File | Description |
|---|---|
| `pipeline_results.csv` | Comment-level sentiment and related pipeline results. |
| `topic_analysis.csv` | Topic assignments and topic-analysis results. |
| `audience_insights_report.json` | Aggregate audience insights and recommendations. |
| `pipeline_metadata.json` | Metadata about the pipeline run. |

The Streamlit dashboard reads these files for display and download.

## Limitations and future improvements

The system is intended to support human analysis, not replace human judgement. Its main limitations and potential improvements include:

- **Neutral-class performance:** neutral comments had the lowest F1-score (0.65). Further analysis of neutral-class errors could guide improvements.
- **Confidence calibration:** 29.95% of predictions in the recorded run fell below the 0.55 review threshold. Confidence values should be calibrated and reviewed rather than treated as guarantees of correctness.
- **Informal and context-dependent language:** sarcasm, slang, dialect, spelling variation, emojis, multilingual text, and missing context can affect predictions.
- **Topic coherence:** broad topic terms should be interpreted alongside representative comments. Vocabulary review and quantitative topic-quality evaluation could improve topic interpretation.
- **Generalisation:** evaluation on larger and more diverse collections from different video categories and language styles would help assess transfer to new domains.
- **Privacy and responsible use:** comments may contain personal or sensitive information. Use data lawfully, minimise retained data, apply appropriate access controls and retention practices, be transparent about automated analysis, and avoid making consequential decisions about individuals from aggregate outputs alone.

## Responsible use

Sentiment labels and topic groupings are model-generated estimates. They can be wrong, incomplete, or misleading when comments lack context. Review low-confidence predictions and representative comments before acting on insights. Do not use the system to profile individual viewers or make consequential decisions about them without appropriate human review.

## Author

**Sri Sathvika Mudari**  
MSc Artificial Intelligence  
University of East London

- GitHub: [github.com/srisathvika](https://github.com/srisathvika)
- LinkedIn: [linkedin.com/in/srisathvika-mudari](https://linkedin.com/in/srisathvika-mudari)

## Acknowledgements

The project uses the [Arshia82sbn YouTube sentiment dataset](https://huggingface.co/datasets/Arshia82sbn/youtube-sentiment-dataset), along with the Python, Scikit-learn, LangGraph, and Streamlit ecosystems.
