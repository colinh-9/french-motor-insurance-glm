# **French Motor Insurance GLM Pricing Analysis**

## **Overview**

This project builds a full **pricing-oriented actuarial modeling workflow** using the well-known **freMTPL2** French Motor Insurance dataset. It replicates the core structure of a real P&C pricing project: cleaning and engineering structured policy data, modeling **claim frequency** and **claim severity**, estimating **pure premium**, and evaluating model performance using industry-standard techniques such as **decile analysis**, **calibration**, and **lift / Gini curves**.

The goal of this project is to demonstrate the full lifecycle of insurance modeling, including data preparation, GLM development, model validation, pricing interpretation, and dashboard creation. This project is designed to closely resemble how pricing teams structure GLM modeling work in a real P&C actuarial setting.


## **Project Objectives**

- Build an end-to-end actuarial predictive modeling pipeline

- Model **ClaimNb** (frequency) and **ClaimAmount** (severity) using GLMs

- Estimate pure premium and understand risk segmentation

- Evaluate model stability and predictive performance

- Build a pricing dashboard in **Tableau** summarizing results

- Present findings with business-focused interpretation

## **Data**

The analysis uses the **freMTPL2freq.csv** and **freMTPL2sev.csv** datasets, which represent:

| File               | Description                                          |
| ------------------ | ---------------------------------------------------- |
| `freMTPL2freq.csv` | Policy-level exposure and claim count information    |
| `freMTPL2sev.csv`  | Individual claim severities for policies with claims |

Total rows processed: **678,013 policies**

Total exposure: **~358,499**

## **Methodology**

### **1. Data preparation**

- Merged frequency & severity datasets into a policy-level analytic base table

- Cleaned categorical variables

- Created engineered features (density bins, region groupings, etc.)

- Calculated exposure-weighted metrics

### **2. Frequency Modeling**

Built GLMs in Python using:

- **Poisson regression**

- **Negative Binomial regression** (overdispersion detected via Poisson deviance)

- Offsets: log(Exposure)

- Predictors: Region, Density, Vehicle characteristics, Driver attributes, etc.

Outputs:

- Expected claim frequency

- Calibration factors

- Decile-level performance charts

### **3. Severity Modeling**

Modeled the conditional cost of claims using:

- **Gamma GLM with log link**

- Alternative severity checks (Lognormal fit, distribution diagnostics)

- Policy-level aggregation for pure premium calculation

Outputs:

- Modeled conditional mean severity

- Distribution diagnostic plots

- Sensitivity to extreme claims

### **4. Pure Premium Estimation**

Combined frequency and severity outputs:

Pure Premium = Expected Frequency x Expected Severity

Then analyzed:

- Risk segmentation

- Region/density effects

- Pricing implications

- Calibration vs. actual payout

### **5. Model Evaluation**

Used multiple tools to assess predictive strength:

- **Decile analysis** comparing predicted vs actual values

- **Calibration curves**

- **Lift charts**

- **Gini coefficient**

- **Exposure distributions** to ensure stability

These were visualized in **Tableau**.

## **Model Evaluation & Visualization**

Your Tableau workbook (French Motor Insurance GLM Pricing Analysis.twbx) contains:

### **1. Lift / Lorenz Curve - Model Discrimination**

[Pure Premium - Lorenz Curve & Gini](reports/figures/Pure%20Premium%20-%20Lorenz%20Curve%20%26%20Gini.png)

<img width="999" height="799" alt="Pure Premium - Lorenz Curve   Gini" src="https://github.com/user-attachments/assets/c157d73f-b755-4e3d-a05e-c55406315ea4" />

### **2. Calibration Curve - Predicted vs. Actual Pure Premium**

[Pure Premium - Actual vs Predicted](reports/figures/Pure%20Premium%20-%20Actual%20vs%20Predicted.png)

<img width="999" height="799" alt="Pure Premium - Actual vs Predicted" src="https://github.com/user-attachments/assets/beee9bb2-11f8-4e18-a742-54285f6a201a" />

### **3. Pure Premium by Population Density**

[Pure Premium - By Population Density](reports/figures/Pure%20Premium%20-%20By%20Population%20Density.png)

<img width="999" height="799" alt="Pure Premium - By Population Density" src="https://github.com/user-attachments/assets/b1943061-77df-4a10-8077-2f1d08d9754e" />

### **4. Pure Premium by Region**

[Pure Premium - By Region](reports/figures/Pure%20Premium%20-%20By%20Region.png)

<img width="999" height="799" alt="Pure Premium - By Region" src="https://github.com/user-attachments/assets/9195ba43-63a6-47c6-86d4-4916875e9422" />


## **Repository Structure**

```
french-motor-insurance-glm/
│
├── data/
│   ├── raw/                 # freMTPL2freq and freMTPL2sev
│   └── processed/           # cleaned and merged datasets
│
├── src/
│   ├── eda/                 # exploratory data analysis
│   ├── modeling/            # GLMs for frequency & severity
│   ├── utils/               # helper functions
│   └── amc/                 # your custom module structure
│
├── tableau/                 # Tableau dashboards (.twbx)
│
├── reports/
│   ├── figures/             # graphs & export images
│   └── summary/             # optional executive summary PDF
│
├── requirements.txt         # Python dependencies
└── README.md
```

## **Running the Project**

### **1. Clone the repository**

```bash
git clone https://github.com/colinh-9/french-motor-insurance-glm.git
cd french-motor-insurance-glm
```

### **2. Install dependencies**

```bash
pip install -r requirements.txt
```

### **3. Run modeling scripts**

```bash
python pipeline.py
python export_calibration.py
python export_lift.py
```

## **Key Insights**

- Frequency is strongly influenced by **Region** and **Density**.

- Severity demonstrates high variance and benefits from Gamma modeling.

- Pure premium segmentation reveals pockets of underpriced risk.

- Calibration suggests the raw model required a correction factor to align with total payout.

- Decile curves show strong predictive ordering, validating the GLM structure.

These insights form the basis of pricing recommendations.

A concise 1-page executive summary is available at:

`reports/summary/French_Motor_Insurance_Executive_Summary.pdf`


## Skills Demonstrated

- Actuarial modeling (Poisson, NB, Gamma GLMs)

- Pure premium estimation

- Predictive modeling workflow design

- Python data engineering

- Data visualization in Tableau

- Exposure-based evaluation methods

- Reproducible project structure

- Communication of technical insights


## **Future Enhancements**

- Add hierarchical / mixed-effects models

- Implement GBMs or GAMs for comparison

- Convert Tableau dashboards to interactive web versions

- Add unit tests to modeling pipeline

- Use Git LFS for large dashboard files

## **License**

This project is for educational and portfolio purposes.


