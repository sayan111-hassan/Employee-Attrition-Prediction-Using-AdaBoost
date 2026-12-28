# Employee Attrition Using AdaBoost Classifier

### AdaBoost Classifier with SMOTE | Team Analytics Avengers

![Python](https://img.shields.io/badge/Python-3-blue?logo=python)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange?logo=scikitlearn)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-orange?logo=jupyter)
![Accuracy](https://img.shields.io/badge/Accuracy-87%25-brightgreen)
![ROC-AUC](https://img.shields.io/badge/ROC--AUC-0.847-blue)

## Project Overview

Employee turnover creates recruitment, onboarding and productivity costs while contributing to the loss of institutional knowledge. This project explores historical HR data to identify factors associated with employee attrition and develop a supervised binary classification model that supports proactive employee retention strategies.

The implemented solution uses **Adaptive Boosting (AdaBoost)** with **SMOTE (Synthetic Minority Over-sampling Technique)** to address class imbalance. It combines exploratory data analysis, feature engineering, model evaluation and business recommendations.

## Objectives

- Identify patterns associated with employee attrition.
- Predict whether an employee leaves or remains with the organization.
- Address the imbalance between employees who leave and those who stay.
- Evaluate performance using accuracy, precision, recall, F1-score and ROC-AUC.
- Translate analytical findings into actionable HR recommendations.

## Dataset

The project uses the IBM HR Analytics Employee Attrition dataset, included as [`HR_Employee_Attrition.csv`](HR_Employee_Attrition.csv).

| Property | Value |
|---|---:|
| Employee records | 1,470 |
| Original columns | 35 |
| Numerical columns | 26 |
| Categorical columns (including target) | 9 |
| Missing values | 0 |
| Employees who stayed | 1,233 (83.9%) |
| Employees who left | 237 (16.1%) |
| Encoded model features | 51 |

**Target variable:** `Attrition` — `Yes = 1` (left), `No = 0` (stayed).

| Feature category | Example attributes |
|---|---|
| Demographics | Age, Gender, MaritalStatus, Education, EducationField |
| Job profile | Department, JobRole, JobLevel, JobInvolvement |
| Compensation | MonthlyIncome, DailyRate, HourlyRate, PercentSalaryHike, StockOptionLevel |
| Satisfaction | JobSatisfaction, EnvironmentSatisfaction, RelationshipSatisfaction, WorkLifeBalance |
| Experience and tenure | TotalWorkingYears, YearsAtCompany, YearsInCurrentRole, YearsSinceLastPromotion, YearsWithCurrManager |
| Working conditions | OverTime, BusinessTravel, DistanceFromHome, TrainingTimesLastYear |

## Technology Stack

| Category | Tools |
|---|---|
| Programming | Python |
| Data analysis | pandas, NumPy, SciPy |
| Visualization | Matplotlib, Seaborn, Plotly |
| Machine learning | scikit-learn |
| Imbalance handling | imbalanced-learn (SMOTE) |
| Environment | Jupyter Notebook / Google Colab |

## Project Workflow

```mermaid
flowchart TD
    A[HR Employee Dataset] --> B[Data Understanding and EDA]
    B --> C[Remove Irrelevant Columns and Encode Target]
    C --> D[Stratified 75:25 Train-Test Split]
    D --> E[Fit Encoder on Training Data]
    E --> F[SMOTE on Training Data Only]
    F --> G[Train AdaBoost Classifier]
    E --> H[Transform Untouched Test Data]
    G --> I[Model Evaluation]
    H --> I
    I --> J[Feature Importance and HR Recommendations]
```

## Exploratory Data Analysis

The notebook explores employee attributes through univariate, bivariate, multivariate and tenure-based analysis, using distribution plots, bar charts, scatter plots, correlation heatmaps and cumulative tenure distributions.

### Key findings

- **Class imbalance:** Only 16.1% of employees left; predicting everyone as staying would already yield approximately 84% accuracy.
- **Overtime:** Attrition was approximately 30.5% among employees working overtime versus 10.4% among those who did not.
- **Job role:** Sales Representatives recorded approximately 39.8% attrition.
- **Early tenure:** Approximately 43% of employees who left had spent two years or less at the company.
- **Compensation:** Lower monthly income was associated with higher attrition.
- **Feature relationships:** Job level and monthly income had a correlation of approximately 0.95.

These are associations observed in the dataset, not established causal relationships.

## Data Preprocessing and Feature Engineering

1. Remove constant columns (`EmployeeCount`, `StandardHours`, `Over18`) and the unique identifier `EmployeeNumber`.
2. Encode the target as binary values.
3. Perform a stratified 75:25 split (`random_state=0`), producing 1,102 training and 368 testing records.
4. One-hot encode the seven categorical predictors while retaining numerical and ordinal features. Fit preprocessing on training data only to avoid leakage.
5. Apply SMOTE (`random_state=42`) only to the training set. Keep the test set unchanged.

Feature scaling is not part of the reported tree-based AdaBoost preprocessing.

### Class balancing

| Class | Before SMOTE | After SMOTE |
|---|---:|---:|
| Stayed (0) | 924 | 924 |
| Left (1) | 178 | 924 |
| Total | 1,102 | 1,848 |

SMOTE generates 746 synthetic minority-class training samples.

## Model Architecture — AdaBoost

AdaBoost is a sequential ensemble learning algorithm that combines weak learners into a stronger classifier. Subsequent learners place greater emphasis on previously misclassified observations.

The reported baseline uses decision stumps (depth-one decision trees).

```python
from sklearn.ensemble import AdaBoostClassifier

adaboost = AdaBoostClassifier(
    n_estimators=200,
    learning_rate=1.0,
    random_state=1
)
adaboost.fit(X_train_resampled, y_train_resampled)
```

## Model Performance

The following results are taken from the saved notebook outputs and project presentation, not from a new execution.

| Metric | Result |
|---|---:|
| Accuracy | 87.23% |
| Precision (attrition class) | 59.68% |
| Recall (attrition class) | 62.71% |
| F1-score (attrition class) | 61.16% |
| ROC-AUC | 0.8467 |

### Confusion matrix

| Actual / Predicted | Stayed | Left |
|---|---:|---:|
| Stayed | 284 | 25 |
| Left | 22 | 37 |

The classifier identifies 37 of 59 actual leavers. Although overall accuracy is high, 22 leavers are missed, demonstrating why recall and F1-score matter for this imbalanced classification problem.

## Feature Importance

The presentation reports the following leading AdaBoost predictors:

| Rank | Feature | Importance (approx.) |
|---|---|---:|
| 1 | MonthlyIncome | 0.104 |
| 2 | YearsAtCompany | 0.058 |
| 3 | JobInvolvement | 0.055 |
| 4 | Age | 0.048 |
| 5 | YearsWithCurrManager | 0.047 |

Other important features include salary hikes, job satisfaction, overtime, environment satisfaction and frequent business travel. Feature importance indicates predictive contribution, not causation.

## Business Recommendations

- Strengthen onboarding and mentoring during the first two years of employment.
- Review workload allocation and excessive overtime.
- Evaluate compensation and career progression opportunities, particularly in entry-level roles.
- Improve employee engagement, manager support and work-life balance.
- Review travel requirements and offer flexibility where possible.

## Repository Structure

```text
.
├── Employee_Attrition_AdaBoost_Analytics_avengers.ipynb
├── HR_Employee_Attrition.csv
├── presentation.pdf
└── README.md
```

## Getting Started

1. Download or clone this repository and open a terminal in the repository directory.
2. Install the required libraries:

   ```bash
   pip install numpy pandas scipy matplotlib seaborn scikit-learn imbalanced-learn plotly jupyter
   ```

3. Launch Jupyter Notebook:

   ```bash
   jupyter notebook
   ```

4. Open [`Employee_Attrition_AdaBoost_Analytics_avengers.ipynb`](Employee_Attrition_AdaBoost_Analytics_avengers.ipynb). Keep the CSV in the same directory.

### Reproducibility note

The uploaded notebook contains saved results but has an incomplete preprocessing section: `preprocessor` is referenced before it is defined, and some encoding cells are duplicated or out of order. Before running the notebook from a fresh kernel, replace the encoding cells between the categorical/numerical column identification and SMOTE with the following block (keeping the original train/test split):

```python
preprocessor = ColumnTransformer([
    ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols),
    ('num', 'passthrough', numerical_cols)
])
X_train_encoded = preprocessor.fit_transform(X_train)
X_test_encoded = preprocessor.transform(X_test)
feature_names = preprocessor.get_feature_names_out()
```

Skip the Google Drive mounting cell when running locally. This suggested repair has not been executed end-to-end; results may vary with library versions and encoding details.

## Limitations and Responsible Use

- The model is evaluated on one held-out split; external validation is needed before real-world use.
- SMOTE applied after one-hot encoding can create fractional categorical representations.
- Demographic attributes may introduce fairness concerns. Audit performance across groups and assess whether such features should be excluded before deployment.
- Predictions should support voluntary employee assistance and aggregate workplace improvements, not punitive or automated employment decisions.

## Future Enhancements

- Benchmark GradientBoostingClassifier, RandomForestClassifier and XGBClassifier against AdaBoost, as proposed in the original problem statement.
- Perform stratified cross-validation with preprocessing and resampling inside each training fold.
- Compare SMOTE with SMOTENC and alternative imbalance-handling approaches.
- Tune hyperparameters and classification thresholds to improve minority-class recall.
- Explore SHAP-based explanations, fairness evaluation and an interactive HR analytics dashboard.

## Project Presentation

View the [project presentation](presentation.pdf) for detailed visualizations, model results and business recommendations.

## Contributors

**Team Analytics Avengers — The Manhattan Project**

- Adrija Sil
- Parthivjit Basak
- Ritav Paul
- Rohan Kumar

## Conclusion

This project demonstrates how ensemble learning and HR analytics can help identify patterns associated with employee turnover. The AdaBoost baseline achieves approximately 87% accuracy and 0.85 ROC-AUC, providing a foundation for further model benchmarking and responsible employee retention research.
