# Bankruptcy Detection Using Machine Learning

## Project Overview

This project is an end-to-end Machine Learning application that predicts the risk of corporate bankruptcy using qualitative business risk indicators.

The goal is to build a classification model that can help identify whether a company is likely to face bankruptcy based on financial and operational risk factors.

The final model is deployed as an interactive **Streamlit web application** where users can enter company risk parameters and receive a bankruptcy prediction along with probability estimation.

---

## Dataset

**Dataset:** UCI Qualitative Bankruptcy Dataset

The dataset contains six qualitative risk factors:

* Industrial Risk
* Management Risk
* Financial Flexibility
* Credibility
* Competitiveness
* Operating Risk

Target variable:

* 0 → Non-Bankruptcy
* 1 → Bankruptcy

---

## Project Workflow

### 1. Exploratory Data Analysis (EDA)

Performed:

* Dataset inspection
* Missing value analysis
* Target distribution analysis
* Feature value analysis
* Correlation analysis

### 2. Data Preprocessing

Steps performed:

* Converted target labels into numerical values
* Defined features and target variables
* Train-test split
* Feature scaling using StandardScaler

### 3. Machine Learning Models

The following classification models were developed:

* Logistic Regression
* Random Forest
* XGBoost
* Support Vector Machine (SVM)
* Decision Tree

---

## Model Evaluation

Models were evaluated using:

* Accuracy
* Precision
* Recall
* F1-score
* ROC-AUC Score

To ensure reliable evaluation and reduce the impact of duplicate patterns in the dataset, **GroupKFold Cross Validation** was applied.

---

## Final Model Performance

### Logistic Regression

Performance:

| Metric    | Score |
| --------- | ----: |
| Accuracy  | 99.2% |
| Precision | 98.9% |
| Recall    | 99.2% |
| F1 Score  | 99.1% |
| ROC-AUC   | 99.9% |

Logistic Regression was selected as the final deployment model due to its strong performance and interpretability.

---

## Streamlit Application

The deployed application allows users to enter:

* Industrial Risk
* Management Risk
* Financial Flexibility
* Credibility
* Competitiveness
* Operating Risk

The application returns:

* Bankruptcy prediction
* Probability score

---

## Technologies Used

* Python
* Pandas
* NumPy
* Scikit-learn
* XGBoost
* Matplotlib
* Seaborn
* Streamlit
* Joblib

---

## Project Structure

```
Bankruptcy_Detector
│
├── app.py                 # Streamlit application
├── logistic_model.pkl     # Trained Logistic Regression model
├── scaler.pkl             # Feature scaler
├── requirements.txt       # Required Python libraries
├── README.md              # Project documentation
```

---

## How to Run Locally

Clone the repository:

```bash
git clone <repository-url>
```

Navigate to the project folder:

```bash
cd Bankruptcy_Detector
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run Streamlit:

```bash
streamlit run app.py
```
<img width="1898" height="970" alt="Screenshot (86)" src="https://github.com/user-attachments/assets/56502d4f-fc2e-42db-bcd0-e7dda74f6a9c" />

---

## Business Impact

This project demonstrates how Machine Learning can support financial risk analysis by identifying companies with potential bankruptcy risk.

Such predictive systems can assist analysts, investors, and financial institutions in making data-driven decisions.

---

## Author

**Nigar Saiyad**

Machine Learning | Data Analytics | AI Projects
