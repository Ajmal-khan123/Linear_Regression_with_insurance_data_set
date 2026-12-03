# Medical Insurance Cost Prediction using Linear Regression

This repository contains an end-to-end data analysis and machine learning project that predicts medical insurance charges (`final_bill`) based on demographic and health-related features using **Linear Regression**.

---

## 📊 Dataset Overview

The dataset (`insurance.csv`) consists of **1,338 records** (1,337 after removing duplicates) and **7 columns**:
* **`age`**: Age of primary beneficiary (numerical)
* **`sex` / `gender`**: Insurance contractor gender (`female`, `male`)
* **`bmi`**: Body Mass Index (numerical)
* **`children`**: Number of children covered by health insurance / dependents (numerical)
* **`smoker`**: Smoking status (`yes`, `no`)
* **`region`**: Beneficiary's residential area in the US (`northeast`, `northwest`, `southeast`, `southwest`)
* **`charges` / `final_bill`**: Individual medical costs billed by health insurance (target variable)

---

## 🛠️ Project Workflow

### 1. Exploratory Data Analysis (EDA)
* Checked data types, summary statistics, and missing values (0 null values found).
* Visualized distributions of numerical variables (`age`, `bmi`, `charges`, `children`) using histograms with KDE curves and boxplots.
* Analyzed categorical feature distributions using count plots (`children`, `smoker`, `bmi`).
* Generated a correlation heatmap to examine relationships between numerical features.

### 2. Data Cleaning & Feature Engineering
* **Deduplication**: Removed 1 duplicate row, resulting in 1,337 clean entries.
* **Renaming**: Renamed `sex` to `gender` and `charges` to `final_bill` for clarity.
* **Binary Encoding**: Mapped `gender` (`female`: 0, `male`: 1) and `smoker` (`no`: 0, `yes`: 1).
* **Feature Creation**: Binned `bmi` into standard health categories (`Underweight`, `Normal`, `Overweight`, `Obesity`).
* **One-Hot Encoding**: Applied `pd.get_dummies()` to `region` (with `drop_first=True`) and `bmi_category`.
* **Feature Scaling**: Standardized `age`, `bmi`, and `children` using `StandardScaler`.

### 3. Feature Correlation Analysis
Using Pearson correlation against `final_bill`, the strongest predictors were identified:
1. **`smoker`**: `0.787` (Strongest positive correlation)
2. **`age`**: `0.298`
3. **`bmi`**: `0.196`

### 4. Model Training & Evaluation
* Split the data into **80% training** and **20% testing** sets (`random_state=32`).
* Trained a `LinearRegression` model from `scikit-learn`.
* Visualized model performance using **Residual Plots** and **Actual vs. Predicted** scatter plots.

#### 📈 Model Metrics
* **R² Score**: ~`73.63%`
* **Mean Squared Error (MSE)**: `30,206,948.83`

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed along with the following libraries:
```bash
pip install pandas numpy seaborn matplotlib scikit-learn scipy jupyter
```

### Running the Notebook
1. Clone this repository or download the `.ipynb` file and `insurance.csv`.
2. Ensure `insurance.csv` is in the same directory as `Insurance_Linear_YnEleU.ipynb`.
3. Launch Jupyter Notebook:
   ```bash
   jupyter notebook Insurance_Linear_YnEleU.ipynb
   ```
4. Run all cells sequentially to reproduce the visualizations, preprocessing steps, and model results.

---

## 💡 Potential Improvements
* **Code Cleanup**: Remove redundant `accuracy_score` calls (which are meant for classification rather than continuous regression) and fix the `mean_absolute_error` print formatting (removing the `* 100` percentage multiplier).
* **Data Leakage Prevention**: Fit `StandardScaler` strictly on `X_train` before transforming `X_test`.
* **Model Experimentation**: Test non-linear models (e.g., Random Forest, Gradient Boosting, XGBoost) or polynomial features to better capture the interaction between smoking status, BMI, and medical charges.
