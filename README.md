# Loan Approval Prediction

An end-to-end machine learning project that predicts whether a loan application will be **approved (Y)** or **rejected (N)** based on applicant details such as income, credit history, loan amount, and property area.

**Tech stack:** Python, pandas, NumPy, scikit-learn, matplotlib, seaborn, Jupyter Notebook

---

## Problem Statement

Banks and lenders receive many loan applications and must decide quickly which ones to approve. The goal of this project is to build a classification model that learns from past applications and predicts the approval decision for new ones, and to understand which factors drive that decision.

## Dataset

- **Training file:** 614 labelled applications
- **Test file:** 367 applications (no labels)
- **Target:** `Loan_Status` (Y = approved, N = rejected). About 69% of training applications are approved and 31% are rejected.

| Feature | Description |
|---|---|
| `Gender`, `Married`, `Dependents`, `Education`, `Self_Employed` | Applicant demographics |
| `ApplicantIncome`, `CoapplicantIncome` | Income of applicant and co-applicant |
| `LoanAmount`, `Loan_Amount_Term` | Loan size and repayment term |
| `Credit_History` | Whether the applicant has a good credit history (1) or not (0) |
| `Property_Area` | Urban, Semiurban, or Rural |

Several columns contain missing values, and the target is imbalanced, so accuracy alone is not a reliable metric.

## Approach

1. **Exploratory Data Analysis:** target distribution, categorical and numeric feature distributions, outliers, features vs. loan status, income and loan-amount bins, and a correlation heatmap.
2. **Feature engineering:**
   - `Total_Income` = ApplicantIncome + CoapplicantIncome
   - `LoanAmount_log` = log of LoanAmount, to reduce right skew
3. **Leakage-free preprocessing:** imputation, scaling, and encoding are done inside a scikit-learn `Pipeline` and `ColumnTransformer`, so values are learned from training data only.
   - Numeric: median imputation, then standard scaling
   - Categorical: most-frequent imputation, then one-hot encoding
   - `Credit_History`: most-frequent imputation
4. **Stratified 80/20 train/validation split** to keep the approved/rejected ratio the same in both sets.
5. **Model comparison** with 5-fold stratified cross-validation: Logistic Regression, Random Forest, and Gradient Boosting.
6. **Evaluation** of the best model on the held-out validation set: confusion matrix, precision, recall, F1, and ROC-AUC.
7. **Feature importance** from Random Forest.
8. **Final model** retrained on all labelled data to generate `submission.csv` for the test set.

## Results

### Cross-validation (5-fold, training split)

| Model | CV ROC-AUC | CV Accuracy |
|---|---|---|
| **Random Forest** | **0.763** | 0.780 |
| Gradient Boosting | 0.742 | 0.766 |
| Logistic Regression | 0.722 | 0.796 |

Random Forest was selected as the best model based on ROC-AUC, which measures how well the model ranks approvals above rejections and is more informative than accuracy on imbalanced data.

### Held-out validation set (123 applications)

| Class | Precision | Recall | F1 |
|---|---|---|---|
| Rejected (N) | 0.83 | 0.63 | 0.72 |
| Approved (Y) | 0.85 | 0.94 | 0.89 |

- **Accuracy:** 0.85
- **ROC-AUC:** 0.836

**Confusion matrix**

| | Predicted Rejected | Predicted Approved |
|---|---|---|
| **Actual Rejected** | 24 | 14 |
| **Actual Approved** | 5 | 80 |

## Key Findings

- **Credit history is the most influential feature** in the Random Forest model.
- Income and loan-amount features (`Total_Income`, `ApplicantIncome`, `LoanAmount`, `CoapplicantIncome`) were the next most important.
- Demographic features (gender, marital status, education, self-employment) contributed very little.
- The model is strong at identifying approvals (recall 0.94) but weaker at catching rejections (recall 0.63): it approved 14 of the 38 loans that should have been rejected.

## Limitations

- The dataset is small, so the validation score (0.836 ROC-AUC) is higher than the cross-validated score (0.763). Both numbers should be read together, and the validation figure is not a guarantee of real-world performance.
- Tree-based feature importance can favour continuous and correlated features (for example, `Total_Income` overlaps with `ApplicantIncome` and `CoapplicantIncome`), so importance values are a guide, not proof of causation.
- Approving a bad loan is usually more costly than rejecting a good one. The default 0.5 decision threshold does not reflect this.
- No hyperparameter tuning was performed.

## Future Improvements

- Use `class_weight='balanced'` and tune the decision threshold to improve recall on rejected loans.
- Hyperparameter tuning with `GridSearchCV` or `RandomizedSearchCV`.
- Add permutation importance for a more reliable feature-importance analysis.
- Try XGBoost or LightGBM.
- Deploy the model as a simple Streamlit app.

## Project Structure

```
loan-approval-prediction-ml/
├── data/
│   ├── Loan Train.csv
│   └── Loan Test.csv
├── Loan_Prediction_Clean.ipynb
├── submission.csv
├── requirements.txt
└── README.md
```

## How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/Pothamsuresh/loan-approval-prediction-ml.git
   cd loan-approval-prediction-ml
   ```
2. Install the dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Open the notebook:
   ```bash
   jupyter notebook Loan_Prediction_Clean.ipynb
   ```
4. Run all cells (Kernel → Restart & Run All). The predictions are saved to `submission.csv`.

## Author

**Pothamsetty Suresh Babu**
B.Tech graduate, Kalasalingam University | Data Science with AI

[LinkedIn](https://www.linkedin.com/in/pothamsetty-suresh-babu-a2a502295) | [GitHub](https://github.com/Pothamsuresh)
