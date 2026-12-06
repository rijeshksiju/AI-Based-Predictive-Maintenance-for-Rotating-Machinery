# AI-Based Predictive Maintenance for Rotating Machinery

## 1. Project Overview

This project develops a machine learning-based predictive maintenance system for rotating machinery using vibration data from the NASA IMS Bearings dataset.

The system extracts statistical features from vibration signals and uses machine learning algorithms to classify bearing conditions as Healthy or Faulty.

The primary objective is to demonstrate how vibration-based condition monitoring and machine learning can help identify potential bearing failures.

## 2. Objectives

- Analyse vibration signals from bearing machinery.
- Extract statistical features from vibration data.
- Develop machine learning models for bearing condition classification.
- Evaluate model performance using different data splitting approaches.
- Identify important features contributing to fault classification.

## 3. Dataset

**Dataset:** NASA IMS Bearings Dataset

**Selected data:** 2nd Test

**Selected channel:** Channel 0 (Bearing 1)

The dataset contains vibration measurements collected during bearing experiments.

The raw dataset is not included in this repository. It must be downloaded separately and extracted before running the program.

## 4. Methodology

The project follows these main stages:

1. Dataset loading and preprocessing.
2. Vibration signal windowing.
3. Statistical feature extraction.
4. Healthy and Faulty label assignment.
5. Machine learning model training.
6. Model evaluation.
7. Result and graph generation.

### Feature Extraction

Eight statistical features are extracted:

- Mean
- Standard Deviation
- Root Mean Square (RMS)
- Kurtosis
- Skewness
- Entropy
- Peak-to-Peak
- Crest Factor

The window size used is 2048 samples.

### Machine Learning Models

The project implements:

- Random Forest (primary model)
- Decision Tree (baseline model)
- Logistic Regression (baseline model)

## 5. Experimental Results

The pipeline generated the following evaluation results:

| Evaluation Method | Accuracy |
|---|---:|
| Random Row-wise Split (80:20) | 100% |
| Chronological File-wise Split (80:20) | 98.32% |

### Chronological Split Performance

| Metric | Result |
|---|---:|
| Accuracy | 98.32% |
| Faulty Precision | 100% |
| Faulty Recall | 90% |
| Faulty F1-Score | 94.74% |

The chronological file-wise evaluation provides a more meaningful assessment of performance on later observations.

## 6. Project Outputs

After successful execution, the program generates a `results` folder containing:

- `features.csv` – Extracted feature dataset.
- `results.json` – Dataset statistics and model evaluation metrics.
- `rms_trend.png` – RMS trend graph.
- `class_distribution.png` – Class distribution graph.
- `confusion_A_random.png` – Confusion matrix for random split.
- `confusion_B_chronological.png` – Confusion matrix for chronological split.
- `feature_importance.png` – Random Forest feature importance graph.

## 7. Requirements

- Python 3.14.10 (tested environment)
- NumPy
- Pandas
- Matplotlib
- SciPy
- Scikit-learn

Install the required libraries using:

```bash
pip install -r requirements.txt
```

## 8. How to Run

### Step 1: Download the Dataset

Download the NASA IMS Bearings dataset and extract the `2nd_test` folder.

### Step 2: Arrange the Dataset

Place the extracted folder inside the project directory:

```text
Project/
│
├── run_pipeline.py
├── requirements.txt
├── README.md
└── Dataset/
    └── 2nd_test/
```

### Step 3: Execute the Program

Open a terminal in the project directory and run:

```bash
python run_pipeline.py --data_dir "Dataset/2nd_test" --channel 0
```

### Step 4: View Results

After execution, the generated CSV file, evaluation metrics and graphs will be available inside the `results` folder.

## 9. Limitations and Future Scope

This project is an offline, dataset-based proof of concept.

No physical sensor installation, live data stream, deployed dashboard or hardware prototype was developed.

Future improvements may include:

- Real-time vibration monitoring.
- Integration with physical vibration sensors.
- Live fault prediction and alert generation.
- Deployment on industrial monitoring systems.

## 10. Repository Contents

AI-Based-Predictive-Maintenance/
│
├── run_pipeline.py
├── requirements.txt
├── README.md
├── Dataset/
└── results/

Project: AI-Based Predictive Maintenance for Rotating Machinery

Dataset Source: NASA IMS Bearings Dataset
