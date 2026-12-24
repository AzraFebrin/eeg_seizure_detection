# Enhancing Neurological Monitoring: Optimizing Machine Learning Pipelines for Real-Time Epileptic Seizure Detection Through EEG Signal Classification

## Project Overview

This repository contains the source code, experimental configurations, Jupyter notebooks and evaluation results developed for Capstone Project 2.

The research investigates the classification performance and computational efficiency of machine learning pipelines for epileptic seizure detection using electroencephalography (EEG) signals.

## Research Methodology

A total of 36 classification pipelines were evaluated using the following combinations:

- **Preprocessing:** Baseline and enhanced preprocessing.
- **Signal representation:** Short-Time Fourier Transform (STFT), Discrete Wavelet Transform (DWT) and Continuous Wavelet Transform (CWT).
- **Feature extraction:** Pretrained VGG16, ResNet50 and InceptionV3.
- **Classification:** Support Vector Machine (SVM) and Random Forest (RF).

Additional experiments were conducted to investigate synthetic artifact contamination, Independent Component Analysis(ICA)-based artifact mitigation and end-to-end computational inference latency.

## Repository Structure

| Directory / File | Description |
|---|---|
| `notebooks/` | Sequential experimental Jupyter notebooks |
| `src/` | Reusable Python implementation modules |
| `configs/` | Experimental configurations and parameters |
| `data/splits/` | Dataset partition indices and associated metadata |
| `images/` | Generated EEG representation images |
| `results/` | Experimental metrics, comparisons and evaluation figures |
| `poster_figures/` | Research poster visualizations |
| `environment.yml` | Conda environment specification |
| `requirements.txt` | Python package dependencies |

## Dataset

The EEG dataset used in this research is available through Kaggle:
              
[EEG Dataset](https://www.kaggle.com/datasets/subirbiswas19/eeg-dataset/data) 

The original dataset contains 11,233 observations. Following duplicate removal, 10,356 unique observations were retained and partitioned using stratified observation-level splitting.

| Subset | Observations |
|---|---:|
| Training | 7,249 |
| Validation | 1,553 |
| Testing | 1,554 |
| Total | 10,356 |

The raw dataset should be downloaded separately and placed in the `data/raw/` directory.

Large generated datasets, extracted feature arrays and trained model artifacts are not included directly in this GitHub repository due to storage considerations. These artifacts can be regenerated through the experimental workflow, subject to the required dependencies and computational resources.

## Experimental Workflow

The notebooks are organized in sequential execution order:

| Notebook | Description |
|---|---|
| 00 | Environment Check |
| 01 | Dataset Exploration |
| 02 | Data Splitting |
| 03 | EEG Preprocessing |
| 04 | STFT Representation |
| 05 | DWT Representation |
| 06 | CWT Representation |
| 07 | VGG16 Feature Extraction |
| 08 | ResNet50 Feature Extraction |
| 09 | InceptionV3 Feature Extraction |
| 10 | SVM Classification |
| 11 | Random Forest Classification |
| 12 | Preprocessing Comparison and Artifact Robustness |
| 13 | Performance Evaluation |
| 14 | Latency Analysis |

## Environment Setup

The experimental workflow was developed using Python, Jupyter Notebook and GPU-accelerated computing on a high-performance computing (HPC) environment equipped with an NVIDIA L4 GPU provided by Sunway University.

The required Python dependencies are documented in `requirements.txt` and `environment.yml`.

The notebooks assume the project directory is located at `~/eeg_seizure_detection`. Users should place the repository at this location or adjust the project directory configuration accordingly.

## Key Experimental Results

The baseline CWT-ResNet50–SVM pipeline was selected according to validation Average Precision.

The enhanced CWT-ResNet50–SVM pipeline achieved the highest observed held-out testing performance in terms of F1-score and Average Precision(AP).

| Evaluation Metric | Enhanced CWT-ResNet50–SVM |
|---|---:|
| Accuracy | 99.16% |
| Precision | 98.85% |
| Sensitivity | 87.76% |
| Specificity | 99.93% |
| F1-score | 92.97% |
| ROC-AUC | 99.77% |
| Average Precision | 98.12% |

The artifact robustness experiment demonstrated partial recovery of classification performance following ICA-based mitigation of synthetic EEG artifacts.

Computational latency measurements were conducted to assess the feasibility of the evaluated pipelines for real-time processing.

## Research Limitations

The experimental evaluation is based on observation-level dataset partitioning rather than patient-independent partitioning. The original EEG signal configuration and clinical label mapping were not independently verified.

The artifact robustness experiment uses controlled synthetic contamination and reference-guided ICA component identification.

Computational latency results represent inference performance under the specified experimental environment and do not establish clinical real-time validation.

## Academic Purpose

This repository was developed for academic research and capstone project assessment. The implemented classification pipelines are intended for experimental evaluation and are not validated for clinical diagnosis or medical deployment.