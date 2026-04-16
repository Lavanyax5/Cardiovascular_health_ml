# Cardiovascular Risk Prediction using Machine Learning
A machine learning project that predicts cardiovascular disease risk using Logistic Regression and Random Forest classifiers, built as part of an undergraduate NTCC research paper at Amity University Dubai.

## Overview
This project applies supervised machine learning to a publicly available cardiovascular disease dataset of 70,000 patient records to classify the presence or absence of cardiovascular disease. The pipeline covers data preprocessing, exploratory data analysis, model training, evaluation, and visualization.

## Results
| Model | Accuracy | AUC |
|---|---|---|
| Logistic Regression | 72% | 0.79 |
| Random Forest | 73% | 0.79 |
| Random Forest (tuned) | 74% | 0.79 |

The tuned Random Forest model achieved the best overall performance across accuracy, true positive rate, and the precision-recall curve.

## Dataset
[Cardiovascular Disease Dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset/data) — Kaggle  
70,000 records, 11 features including age, height, weight, blood pressure, cholesterol, glucose, smoking, alcohol intake, and physical activity.

## Tech Stack
- **Language:** Python 3.13
- **Libraries:** pandas, NumPy, scikit-learn, Matplotlib, Seaborn
- **Environment:** Jupyter Notebook

## Project Structure
```
├── cardiovascular_ml.ipynb   # Notebook: preprocessing, training, evaluation
├── cardio_train.csv          # Dataset (not included — download from Kaggle link above)
└── README.md
```
## How to Run
1. Clone the repo
```bash
   git clone https://github.com/Lavanyax5/Cardiovascular_health_ml.git
   cd Cardiovascular_health_ml
```
2. Install dependencies
```bash
   pip install pandas numpy scikit-learn matplotlib seaborn
```
3. Download the dataset from [Kaggle](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset/data) and place `cardio_train.csv` in the project root.
4. Open and run the notebook
```bash
   jupyter notebook cardiovascular_ml.ipynb
```

## Pipeline
1. **Data loading & inspection** — load CSV, check for missing values
2. **Preprocessing** — drop ID column, one-hot encode categorical variables (gender, cholesterol, glucose), normalize features with `StandardScaler`
3. **EDA** — age distribution histogram, correlation heatmap
4. **Train/test split** — 80/20
5. **Model training** — Logistic Regression and Random Forest (100 estimators)
6. **Evaluation** — confusion matrix, classification report, accuracy score
7. **Visualization** — ROC curve, precision-recall curve, feature importance bar chart
8. **Hyperparameter tuning** — GridSearchCV on Random Forest (best params: max_depth=10, min_samples_split=5, n_estimators=200)

## Key Findings
- Both base models achieved similar AUC scores (0.79), indicating comparable discriminative ability
- Hyperparameter tuning via GridSearchCV improved Random Forest accuracy from 73% to 74%
- Age was the most influential feature (importance ~0.31), followed by weight, systolic blood pressure (ap_hi), height, and diastolic blood pressure (ap_lo)
- Random Forest showed a more gradual precision-recall decline, making it more suitable for high-recall healthcare scenarios
- Both models exhibited a slight bias toward predicting the negative class (no disease)

## Research Context
This project was developed as part of an NTCC (Non-Teaching Credit Course) research paper titled *"Health Monitoring in Smart Cities: An AI and Machine Learning Approach"* submitted as part of the Non-Teaching Credit Course (NTCC) requirement at Amity University Dubai (Dec 2024), under the guidance of Dr. Anand Kumar.

## Future Work
- Ensemble methods (bagging/boosting) for further accuracy gains
- Data augmentation to improve false negative detection
- Validation on real-world clinical data
- Bias mitigation analysis across demographic groups
