# Lead Potential Classification – Sales Effectiveness Project

## 📌 Project Overview

This project focuses on **classifying sales leads into High Potential and Low Potential** to help the sales team prioritize follow-ups and improve overall conversion efficiency.

The solution is built using **supervised machine learning**, with a complete workflow from **EDA → preprocessing → feature engineering → model building → evaluation → final model selection**.

---

## 🎯 Business Objectives

### Business Case 1 – Sales Effectiveness Insights
- Analyse historical lead data to understand:
  - Which **sources** generate more leads
  - Which **sales agents** handle more leads
  - Which **locations** and **delivery modes** are more active
  - How **lead status** is distributed (converted, junk, not responding, etc.)
- Provide **data-driven insights** to support sales and marketing decisions.

### Business Case 2 – Lead Category Prediction
- Build a machine learning model to classify each lead as:
  - **High Potential (0)**
  - **Low Potential (1)**
- Help the sales team **focus efforts on high-potential leads** and reduce time spent on low-quality leads.

---

## 🧾 Dataset Description

The dataset contains historical lead-level information from a CRM/sales system.

**Key features used:**

- `Product_ID` – Categorical product identifier  
- `Source` – Lead source (Call, Website, Live Chat, Campaigns, Referrals, etc.)  
- `Sales_Agent` – Agent handling the lead  
- `Location` – City/region of the lead  
- `Delivery_Mode` – Mode of service delivery  
- `Status` – Original lead status (Converted, Junk Lead, Not Responding, Potential, Long Term, etc.)

A new target column was created:

- `Lead_Category`  
  - **0 → High Potential** (e.g., converted, potential, in progress positive, long term, open)  
  - **1 → Low Potential** (e.g., junk lead, not responding, lost, just enquiry, in progress negative)

---

## 📊 Exploratory Data Analysis (EDA)

Performed:

- **Univariate analysis**
  - Distribution of Product_ID, Source, Sales_Agent, Location, Delivery_Mode, Status
- **Bivariate analysis**
  - `Status` vs Source, Sales_Agent, Location, Delivery_Mode
- **Multivariate analysis**
  - Source + Sales_Agent combinations
  - Crosstabs of Source/Location with Status

Key insights:

- Few products and sources dominate the lead volume.
- Lead distribution among agents and locations is highly imbalanced.
- Majority of leads fall into **Junk Lead** and **Not Responding**, with a smaller share of converted/potential leads.
- No single feature was highly correlated with the target, so all engineered features were retained to preserve information.

---

## 🧹 Data Preprocessing & Feature Engineering

Key preprocessing steps:

- Dropped irrelevant columns like:
  - `Created` (timestamp)
  - `Mobile`
  - `EMAIL`
- Handled missing values using:
  - Mode imputation for `Product_ID`
  - `'unknown'` category for `Source`, `Location`, `Sales_Agent`, `Delivery_Mode`
- Cleaned categorical text:
  - Converted to lowercase
  - Stripped extra spaces
  - Standardized categories (e.g., `CONVERTED` → `converted`)
- Grouped similar `Source` values to reduce sparsity:
  - Multiple live chat variants → **`live chat`**
  - Campaign related → **`campaign`**
  - Referral related → **`recommendation`**
- Created target label:
  - Mapped `Status` values into **High Potential (0)** and **Low Potential (1)** as `Lead_Category`
- Encoded categorical features:
  - Label Encoding for some ID-like columns
  - One-Hot Encoding (`pd.get_dummies`) for `Source`, `Location`, `Delivery_Mode`
- Handled class imbalance using **SMOTE** on the training set
- Compared models using both:
  - All encoded features (~50 columns)
  - Reduced feature set after feature engineering (~36 columns)

---

## 🤖 Models Trained

The following models were trained and evaluated:

1. **Logistic Regression**
2. **Random Forest Classifier**
3. **XGBoost Classifier**
4. **Support Vector Classifier (SVC)**
5. **K-Nearest Neighbors (KNN)**
6. **Random Forest (Tuned with RandomizedSearchCV)**
7. **XGBoost (Tuned with RandomizedSearchCV)**

Evaluation metrics used:

- Accuracy  
- Precision  
- Recall  
- F1-Score  
- Confusion Matrix  

---

## 🏆 Final Model Selection

Although multiple models produced similar overall accuracy and F1-scores (around ~0.68–0.73), final selection was made based on **business impact**.

- The target encoding was:
  - `0 = High Potential`
  - `1 = Low Potential`
- Correctly identifying class **0 (High Potential)** is more important than classifying Low Potential, since **missing a high-potential lead is more costly**.

From the confusion matrix comparison:

- **Tuned XGBoost** correctly predicted **more High Potential leads (class 0)** than other models (e.g., more true positives for class 0 compared to SVC).
- This means XGBoost missed fewer high-value leads (lower false negatives for class 0).

👉 **Final Selected Model: _XGBoost (Tuned)_**

**Reason:**
> It provided strong overall F1-score and accuracy, and more importantly, it correctly identified a higher number of High Potential leads (class 0), which aligns with the core business objective.

---

## 📈 Results (Summary)

- Final model: **XGBoost Classifier (Tuned)**  
- Performance on test set (approximate values, update with your exact scores):
  - Accuracy: ~**69%**
  - F1-Score: ~**0.73**
  - Good recall and precision balance for High Potential class (0)
- Confusion matrix analysis showed that the model:
  - Captures more High Potential leads
  - Minimizes missed opportunities for conversion

---

## 🛠 Tech Stack

- **Language:** Python  
- **Environment:** Jupyter Notebook  
- **Libraries:**
  - `pandas`, `numpy`
  - `matplotlib`, `seaborn`
  - `scikit-learn`
  - `imblearn` (SMOTE)
  - `xgboost`
