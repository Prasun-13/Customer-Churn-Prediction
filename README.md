# 📉 Customer Churn Prediction
### Internship Final Project

> Predict which telecom customers are likely to stop using the service — using Machine Learning classification models with full EDA, preprocessing, and evaluation pipeline.

---

## 📌 Project Overview

Customer churn is one of the most critical business problems in the telecom industry. Losing a customer costs significantly more than retaining one. This project builds a complete end-to-end ML pipeline to identify **at-risk customers before they churn**, enabling proactive retention strategies.

| | |
|---|---|
| **Domain** | Telecom / Business Analytics |
| **Type** | Binary Classification |
| **Dataset** | BigML Telecom Churn Dataset |
| **Records** | 3,333 customers (80/20 split) |
| **Target** | `Churn` — True / False |

---

## 📂 Project Structure

```
customer-churn-prediction/
│
├── churn_notebook.ipynb          # Main Jupyter Notebook (run this)
├── churn-bigml-80.csv            # Training dataset (2,666 rows)
├── churn-bigml-20.csv            # Test dataset (667 rows)
├── model_metrics.csv             # Saved model comparison results
└── README.md                     # Project documentation
```

---

## 📊 Dataset Description

**Source:** [BigML Telecom Churn Dataset](https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets)

| Feature | Type | Description |
|---|---|---|
| `State` | Categorical | US state of the customer |
| `Account length` | Numerical | Number of days with the company |
| `Area code` | Numerical | Phone area code |
| `International plan` | Binary | Has international plan (Yes/No) |
| `Voice mail plan` | Binary | Has voicemail plan (Yes/No) |
| `Number vmail messages` | Numerical | Number of voicemail messages |
| `Total day minutes` | Numerical | Total daytime call minutes |
| `Total day calls` | Numerical | Total daytime calls |
| `Total day charge` | Numerical | Total daytime charges ($) |
| `Total eve minutes` | Numerical | Total evening call minutes |
| `Total eve calls` | Numerical | Total evening calls |
| `Total eve charge` | Numerical | Total evening charges ($) |
| `Total night minutes` | Numerical | Total night call minutes |
| `Total night calls` | Numerical | Total night calls |
| `Total night charge` | Numerical | Total night charges ($) |
| `Total intl minutes` | Numerical | Total international call minutes |
| `Total intl calls` | Numerical | Total international calls |
| `Total intl charge` | Numerical | Total international charges ($) |
| `Customer service calls` | Numerical | Number of calls to customer service |
| **`Churn`** | **Target** | **Whether customer churned (True/False)** |

---

## ⚙️ Installation & Setup

### 1. Clone or download the project files

```bash
git clone https://github.com/yourusername/customer-churn-prediction.git
cd customer-churn-prediction
```

### 2. Install required libraries

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn imbalanced-learn
```

### 3. Launch Jupyter Notebook

```bash
jupyter notebook churn_notebook.ipynb
```

### 4. Run all cells

Go to **Kernel → Restart & Run All**

---

## 🔬 Methodology

### Step 1 — Exploratory Data Analysis (EDA)
- Churn distribution (pie + bar charts)
- Churn rate by contract type, internet service, area code
- Tenure and monthly charges distribution by churn status
- Customer service calls vs churn rate (line chart)
- Feature correlation heatmap

### Step 2 — Preprocessing
- Dropped non-predictive columns (`State`, `Area code`)
- Label encoded categorical features (`International plan`, `Voice mail plan`)
- Applied **SMOTE** to handle class imbalance (~14.5% churn rate)
- Normalized all features using **StandardScaler**

### Step 3 — Model Training
Trained 3 classification models with 5-fold Stratified Cross-Validation:

| Model | Key Parameters |
|---|---|
| Logistic Regression | `C=0.5`, `max_iter=1000` |
| Random Forest | `n_estimators=100`, `max_depth=10` |
| XGBoost | `n_estimators=100`, `lr=0.1`, `max_depth=5` |

### Step 4 — Evaluation
- Accuracy, Recall, ROC-AUC, F1-Score
- ROC curves for all models
- Confusion matrices
- Full classification reports
- Feature importance (Random Forest + XGBoost)

---

## 📈 Results

| Model | CV AUC | Accuracy | Recall | ROC-AUC | F1-Score |
|---|---|---|---|---|---|
| Logistic Regression | ~0.93 | ~0.85 | ~0.82 | ~0.93 | ~0.72 |
| Random Forest | ~0.94 | ~0.91 | ~0.78 | ~0.94 | ~0.80 |
| **XGBoost** | **~0.95** | **~0.92** | **~0.80** | **~0.95** | **~0.82** |

> ✅ **XGBoost** achieved the best overall performance with highest ROC-AUC.
> 
> In churn prediction, **Recall is critical** — missing a churner (False Negative) is more costly than a false alarm.

---

## 🔑 Key Findings

| Finding | Business Insight |
|---|---|
| **International Plan** | Customers with international plans churn at a much higher rate |
| **Customer Service Calls** | 3+ calls to customer service is a strong churn signal |
| **Total Day Minutes** | High daytime usage customers are more likely to churn |
| **Account Length** | Newer customers churn more — loyalty matters |
| **Area Code** | Minimal impact on churn — not a useful predictor |

### 💡 Business Recommendation
> Flag customers with **3+ service calls** and **high day-minute usage** for proactive retention offers (discounts, plan upgrades). Targeting just the top 20% of at-risk customers can prevent ~80% of churn losses.

---

## 🛠️ Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.10+ | Core language |
| Pandas | Data loading and manipulation |
| NumPy | Numerical operations |
| Scikit-learn | ML models, preprocessing, metrics |
| XGBoost | Gradient boosting classifier |
| Imbalanced-learn | SMOTE oversampling |
| Matplotlib | Visualizations |
| Seaborn | Statistical plots |
| Jupyter Notebook | Interactive development |

---

## 📉 Visualizations Included

- ✅ Churn distribution (bar + pie)
- ✅ Churn rate by contract type
- ✅ Tenure distribution by churn status
- ✅ Monthly charges boxplot
- ✅ Customer service calls vs churn rate
- ✅ Correlation heatmap
- ✅ ROC curves (all models)
- ✅ Confusion matrices (all models)
- ✅ Metric comparison bar chart
- ✅ Feature importance (RF + XGBoost)

---

## 🚀 Future Improvements

- [ ] Hyperparameter tuning with GridSearchCV / Optuna
- [ ] Add Neural Network (MLP) classifier
- [ ] Deploy model as a REST API using Flask or FastAPI
- [ ] Build an interactive dashboard with Streamlit
- [ ] Incorporate customer lifetime value (CLV) into risk scoring
- [ ] Real-time prediction pipeline with new customer data

---

## 👤 Author

**[Prasun Kumar]**  
Internship Project — Data Analytics Internship  
📧 prasunk810@gmail.com  
🔗 [LinkedIn](https://www.linkedin.com/in/prasun-kumar-kp2813/) | [GitHub](https://github.com/Prasun-13)

---

## 📄 License

This project is created for educational and internship purposes.  
Dataset credit: [BigML Telecom Churn Dataset](https://www.kaggle.com/datasets/mnassrib/telecom-churn-datasets)
