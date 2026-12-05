# Machine Learning based credit card fraud detection

A machine learning project focused on detecting fraudulent credit card transactions using the IEEE-CIS Fraud Detection dataset.

The project starts with traditional machine learning models and will be extended to Graph Neural Networks (GNNs) to investigate relationships between transactions, accounts, devices, and other available attributes.

## Project Overview

Credit card fraud detection is a challenging classification problem because fraudulent transactions represent a small percentage of total transactions.

This project focuses on handling class imbalance, preventing data leakage, maintaining chronological evaluation, and comparing machine learning approaches using appropriate performance metrics.

## Dataset

**Dataset:** IEEE-CIS Fraud Detection  
**Source:** [Kaggle — IEEE-CIS Fraud Detection](https://www.kaggle.com/competitions/ieee-fraud-detection/data)

The dataset includes transaction records and supplementary identity information.

| Property | Value |
|---|---|
| Total transactions | 590,540 |
| Transaction features | 394 columns |
| Identity features | 41 columns |
| Integrated dataset | 590,540 rows × 434 columns |
| Training transactions | 413,378 |
| Validation transactions | 88,581 |
| Test transactions | 88,581 |

A chronological 70:15:15 split is used to maintain temporal ordering and reduce the risk of future-information leakage.

## Project Progress

### Phase 1 — Dataset Validation and Graph Feasibility

- Validated transaction and identity datasets.
- Checked transaction identifiers, duplicates, and missing information.
- Examined chronological ordering.
- Investigated the feasibility of constructing transaction graphs.
- Completed research consistency checks.

**Notebook:** `notebooks/01_dataset_validation.ipynb`

### Phase 2 — Data Preparation and Exploratory Analysis

- Integrated transaction and identity information.
- Performed exploratory data analysis.
- Analyzed fraud distribution, missing values, and feature quality.
- Implemented chronological dataset partitioning.
- Developed leakage-aware preprocessing using training-only fitting.
- Applied missing-value handling, numerical scaling, one-hot encoding, and frequency encoding.
- Produced 491 model-ready features.
- Saved processed datasets and preprocessing components locally.

**Notebook:** `notebooks/02_data_preparation.ipynb`

### Phase 3 — Traditional Machine Learning Baselines

Implemented and evaluated three baseline approaches:

1. Dummy Classifier
2. Logistic Regression
3. XGBoost

Additional experiments included:

- Class imbalance handling.
- Evaluation of 17 hyperparameter configurations.
- Validation-based threshold optimization.
- Computational benchmarking.
- Model serialization and restoration checks.
- ROC-AUC, Average Precision, precision, recall, F1-score, and confusion matrix analysis.

**Notebook:** `notebooks/03_ml_baselines.ipynb`

## Model Performance

The best baseline model identified during validation was the tuned XGBoost classifier.

| Metric | Tuned XGBoost |
|---|---:|
| Average Precision (AP) | 0.6046 |
| ROC-AUC | 0.9270 |
| Accuracy | 0.9739 |
| Precision | 0.6499 |
| Recall | 0.5224 |
| F1-score | 0.5792 |
| Optimized decision threshold | 0.17020899 |

These are **validation-set results**, not final held-out test results.

The tuned model improves the balance between fraud detection and false positives through validation-based threshold selection.

## Technologies Used

- Python
- NumPy and Pandas
- Scikit-learn
- XGBoost
- Matplotlib
- Jupyter Notebook
- Git and GitHub

Graph learning libraries and related technologies will be documented as their implementations are completed.

## Repository Structure

```text
credit-card-fraud-detection/
├── notebooks/
│   ├── 01_dataset_validation.ipynb
│   ├── 02_data_preparation.ipynb
│   └── 03_ml_baselines.ipynb
├── .gitignore
└── README.md
```

Raw datasets, processed arrays, saved models, and local backups are excluded from Git version control.

## Running the Project

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install the required libraries.
4. Download the IEEE-CIS Fraud Detection dataset from Kaggle.
5. Place the required datasets under the local `data/raw/` directory.
6. Execute the notebooks in numerical order.

The notebooks use locally generated data and model artifacts. Running later phases requires completing the preceding preprocessing stages.

A fully automated installation and reproduction workflow is not yet provided.

## Upcoming Development

The next phase focuses on graph construction and validation, followed by GraphSAGE and more advanced GNN-based fraud detection experiments.

Planned research areas include:

- Temporal graph learning.
- Heterogeneous graph modeling.
- Camouflage-resistant graph learning.
- Imbalance-aware graph learning.
- Explainable graph AI.
- Chronological performance analysis.

These features are planned and should not be considered implemented yet.

## Project Status

**Completed:** Dataset validation, preprocessing, exploratory analysis, and traditional ML baselines.

**Next:** Phase 4 — Graph Construction and Validation.

## Author

Developed by [RakeshhCODES](https://github.com/RakeshhCODES) as a B.Tech Computer Science and Engineering minor project.
