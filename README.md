# DataScience Final Project – CSC 3221
## Mobile Money Transaction Analysis: Predicting Next-Month Transaction Volume

### Group: Theta-Lambda

| Full Name                    | Matricule       |
|------------------------------|-----------------|
| Nguend Arthur Johann         | ICTU20223180    |
| Raouda Mahamat Youssouf      | ICTU20241937    |
| Abdel-kader Bilal Alamine    | ICTU20233763    |
| Samuel Chikuka Opara         | ICTU20223142    |
| Mary-lucy Ayukotang Silla    | ICTU20241109    |

**Course:** CSC 3221 – Introduction to Data Science  
**Instructor:** Dr. Fotsing Kuetche | **Institution:** ICT University  
**Deadline:** Sunday 3rd May 2026

---

## How to Run (Step-by-Step)

### Step 1 — Install dependencies
Open a terminal and run:
```
pip install pandas numpy scikit-learn xgboost matplotlib seaborn scipy openpyxl jupyter notebook
```

### Step 2 — Launch Jupyter FROM the project root folder
```
cd DataScience_Final_GroupX_ThetaLambda
jupyter notebook
```
⚠️  It is critical to launch from INSIDE this folder, not from Downloads or Desktop.

### Step 3 — Run notebooks IN ORDER

| Order | Notebook | Folder | What it does |
|-------|----------|--------|--------------|
| 1st | data_cleaning.ipynb | 2_Data_Cleaning/ | Cleans data, engineers 43 features |
| 2nd | exploratory_analysis.ipynb | 3_EDA/ | Generates 8 visualizations |
| 3rd | modeling.ipynb | 4_Modeling/ | Trains 5 models, saves best |

For each notebook: **Kernel → Restart & Clear Output**, then run cells top to bottom with Shift+Enter.

---

## File Structure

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
