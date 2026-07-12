# Sales Forecasting & Demand Intelligence System

**Internship Project — Week 3 & 4 | Xylofy AI | July 2026**  
**Author:** Dipanshu | B.Tech CSE | GJUS&T, Hisar

---

## Problem Statement
Retail companies lose crores every year due to poor demand forecasting — 
overstocking wastes capital, understocking loses sales. This project builds 
an end-to-end intelligent sales forecasting system using 4 years of Superstore 
sales data.

---

## Dataset
- **Primary:** Superstore Sales Dataset (train.csv) — 9,800 rows, 4 years (2015–2018)
- **Source:** [Kaggle — Superstore Sales](https://www.kaggle.com/datasets/rohitsahoo/sales-forecasting)

---

## What This Project Covers
| Task | Description |
|------|-------------|
| Task 1 | Data Loading, Time Feature Engineering & Deep EDA |
| Task 2 | Time Series Decomposition & ADF Stationarity Test |
| Task 3 | 3 Forecasting Models — SARIMA, Prophet, XGBoost |
| Task 4 | Segment-level Forecasting by Category & Region |
| Task 5 | Anomaly Detection — Isolation Forest & Z-Score |
| Task 6 | Product Demand Segmentation — K-Means + PCA |
| Task 7 | Interactive Streamlit Dashboard (4 pages) |
| Task 8 | Executive Business Report for CFO/Supply Chain Head |

---

## Model Comparison Results
| Model   | MAE       | RMSE      | MAPE   |
|---------|-----------|-----------|--------|
| SARIMA  | 14,862    | 45,677    | 17.89% |
| Prophet | 14,501    | 19,156    | 17.76% |
| XGBoost | 19,639    | 21,961    | 23.54% |

**Best Model: Prophet** — lowest MAE and MAPE, most suitable for production use.

---

## Key Findings
- Technology generates the highest revenue ($827,456 over 4 years)
- West region shows strongest consistent growth (70% increase 2015–2018)
- Sales Representatives have the highest attrition — wait, wrong project 😄
- Copiers show extreme volatility — high risk for inventory planning
- Machines is the only sub-category with negative growth (-29.79%)

---

## Live Dashboard
🔗 [Streamlit App](https://sales-forecasting77.streamlit.app) ← update after deployment

---

## Project Structure

SalesForecasting_Dipanshu/

├── analysis.ipynb       # Complete Jupyter Notebook (8 tasks)

├── train.csv            # Superstore Sales dataset

├── app.py               # Streamlit dashboard

├── requirements.txt     # Python dependencies

├── summary.pdf          # Executive business report

└── charts/              # All visualization PNGs

## Tools Used
Python, Pandas, NumPy, Statsmodels, Prophet, XGBoost, Scikit-learn,
Matplotlib, Seaborn, Streamlit, Git, GitHub

---

## Author
**Dipanshu** | B.Tech CSE (2024–2028) | GJUS&T, Hisar  
GitHub: [dipanshu-hr16](https://github.com/dipanshu-hr16) |
LinkedIn: [dipanshu7781](https://linkedin.com/in/dipanshu7781)
