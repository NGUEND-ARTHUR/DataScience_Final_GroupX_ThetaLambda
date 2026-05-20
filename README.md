# 📊 Mobile Money Transaction Analysis: Predicting Next-Month Transaction Volume

**A Data Science Project** | CSC 3221 – Introduction to Data Science | ICT University

---

## 🎯 Project Overview

This project analyzes **12,624 financial transaction records** from 42 mobile money users in Africa to predict next-month transaction volumes. Using advanced feature engineering and machine learning, we developed a **XGBoost model** that outperforms baseline predictions by **19%** with an R² of 0.231.

**Key Finding:** Transaction patterns are strongly influenced by rolling averages of previous months' activity, demonstrating that user behavior exhibits temporal dependencies.

---

## 👥 Team: Theta-Lambda

| Name | ID | Role |
|------|----|----|
| **Nguend Arthur Johann** | ICTU20223180 | Project Lead, Data Collection & Anonymization |
| **Raouda Mahamat Youssouf** | ICTU20241937 | Data Cleaning & Feature Engineering |
| **Abdel-kader Bilal Alamine** | ICTU20233763 | Exploratory Data Analysis & Visualizations |
| **Samuel Chikuka Opara** | ICTU20223142 | Modeling & Hyperparameter Tuning |
| **Mary-lucy Ayukotang Silla** | ICTU20241109 | Report Writing & Presentation |

👉 See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for detailed responsibilities.

---

## 📈 Key Results

| Metric | Value |
|--------|-------|
| **Dataset Size** | 12,624 transaction records |
| **Number of Users** | 42 mobile money customers |
| **Features Engineered** | 43 monthly features |
| **Best Model** | XGBoost Regressor |
| **Best Model R² Score** | 0.231 |
| **Mean Absolute Error** | 86,370 XAF (~USD 150) |
| **Improvement vs. Baseline** | +19% |
| **Top Predictive Feature** | 3-month rolling average |

---

## 📁 Dataset Description

### Data Source
- **52 Excel files** containing transaction data
- **42 unique users** (scraped with informed consent)
- **Time Period:** Historical transaction logs from mobile money platforms
- **Features:** Transaction amounts (XAF), transaction types, timestamps

### Data Characteristics
```
Total Records:      12,624 transactions
Users:              42 individuals
Time Range:         Monthly aggregated data
Target Variable:    Next-month transaction volume (continuous)
```

### Privacy & Ethics
✅ User consent obtained via formal Informed Consent Form  
✅ Data anonymized using randomization and aggregation  
✅ No personally identifiable information retained  
✅ Quality assessed before modeling  

See [1_Data_Collection/](1_Data_Collection/) for data collection reports and consent forms.

---

## 🔍 Methodology

### Phase 1: Data Collection & Cleaning
- Aggregated 52 Excel files into structured format
- Handled missing values via forward fill and interpolation
- Removed outliers using statistical methods (IQR, z-score)
- Anonymized user identifiers
- **Output:** `cleaned_data.csv` with 12,624 records

### Phase 2: Feature Engineering
Created **43 engineered features** including:
- **Rolling Averages:** 3-month, 6-month, 12-month rolling means
- **Lag Features:** Previous month, 2-month, 3-month lags
- **Trend Features:** Month-over-month growth rates
- **Seasonal Features:** Month of year, quarter indicators
- **User Metrics:** User-level mean, std, min, max
- **Temporal Features:** Day of week, time-based indicators

### Phase 3: Exploratory Data Analysis (EDA)
Generated **15 visualizations** including:
- Amount distribution across transaction types
- Time-series trends and seasonality
- Correlation heatmaps
- Segment-wise boxplots
- Feature importance rankings

See [3_EDA/visualizations/](3_EDA/visualizations/) for all plots.

### Phase 4: Modeling & Evaluation
**Models Trained:**
1. Linear Regression (baseline)
2. Decision Tree Regressor
3. Random Forest Regressor
4. Gradient Boosting Regressor (LightGBM)
5. **XGBoost Regressor** ⭐ (Best Performer)

**Evaluation Metrics:**
- R² Score
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- Mean Absolute Percentage Error (MAPE)

**Best Model Selection:** XGBoost selected based on R² and MAE trade-off.

---

## 🚀 Quick Start

### Prerequisites
- Python 3.8+
- pip package manager
- ~2GB disk space for dependencies

### Installation

**Step 1: Clone the repository**
```bash
git clone https://github.com/YOUR_USERNAME/DataScience_Final_GroupX_ThetaLambda.git
cd DataScience_Final_GroupX_ThetaLambda
```

**Step 2: Create a virtual environment** (Optional but recommended)
```bash
python -m venv venv

# On Windows:
venv\Scripts\activate

# On macOS/Linux:
source venv/bin/activate
```

**Step 3: Install dependencies**
```bash
pip install -r requirements.txt
```

---

## 📖 How to Run the Project

### Option A: Run Jupyter Notebooks (Recommended)

```bash
# Launch Jupyter from the project root
jupyter notebook
```

Then open and run these notebooks **IN ORDER**:

| # | Notebook | Folder | Purpose |
|---|----------|--------|---------|
| 1 | `data_cleaning.ipynb` | `2_Data_Cleaning/` | Load raw data → engineer features → create train/val/test splits |
| 2 | `exploratory_analysis.ipynb` | `3_EDA/` | Analyze patterns → generate 15 visualizations → document insights |
| 3 | `modeling.ipynb` | `4_Modeling/` | Train 5 models → evaluate performance → save best model |

**For each notebook:**
1. Click **Kernel → Restart & Clear Output**
2. Run all cells top-to-bottom with **Shift+Enter**
3. Monitor output and plots

### Option B: Run Python Scripts

```bash
# Run data cleaning
python 2_Data_Cleaning/data_cleaning.py

# Run EDA
python 3_EDA/eda_analysis.py

# Run modeling
python 4_Modeling/modeling.py
```

---

## 📊 Project Structure

```
DataScience_Final_GroupX_ThetaLambda/
│
├── README.md
├── CONTRIBUTIONS.md
├── requirements.txt
│
├── 1_Data_Collection/
│   ├── raw_data_anonymized.csv      ← 12,624 financial records (42 users)
│   ├── raw_data_structured.csv      ← same file, name used by notebooks
│   ├── data_quality_report.txt
│   └── anonymization_script.py
│
├── 2_Data_Cleaning/
│   ├── data_cleaning.ipynb          ← ▶ RUN 1ST
│   ├── data_cleaning.py             ← standalone script version
│   ├── cleaned_data.csv
│   ├── monthly_features.csv
│   ├── meta.json                    ← feature names & split info
│   ├── scaler.pkl / scaler_robust.pkl
│   ├── X_train/val/test.npy         ← pre-computed splits (ready to use)
│   ├── y_train/val/test.npy
│   └── cleaning_report.pdf
│
├── 3_EDA/
│   ├── exploratory_analysis.ipynb   ← ▶ RUN 2ND
│   ├── eda_analysis.py
│   ├── monthly_features.csv         ← copy for notebook convenience
│   ├── raw_data_structured.csv      ← copy for notebook convenience
│   ├── eda_report.pdf
│   ├── key_insights.json
│   ├── descriptive_stats.csv
│   └── visualizations/              ← 15 saved plot images
│
├── 4_Modeling/
│   ├── modeling.ipynb               ← ▶ RUN 3RD
│   ├── modeling.py
│   ├── best_model.pkl               ← saved XGBoost model
│   └── results/
│       ├── model_comparison.pdf
│       ├── model_comparison.csv
│       ├── model_results.json
│       └── feature_importances.csv
│
├── 5_Report/
│   └── Final_Report_CSC3221_ThetaLambda.pdf
│
└── 6_Presentation/
    ├── Presentation_Slides_ThetaLambda.pptx
    └── demo_video.mp4
```

## Key Results
- **Dataset:** 52 Excel files → 42 users → 12,624 financial SMS records
- **Features:** 43 engineered monthly features
- **Best Model:** XGBoost — R²=0.231, MAE=86,370 XAF (+19% over baseline)
- **Top Feature:** rolling3_amount (3-month rolling average)
