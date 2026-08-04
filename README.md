# FUTURE_DS_01
# Superstore Sales Performance Analytics

**Future Interns — Data Science & Analytics, Task 01**

## 📌 Project Overview
A business sales performance analysis of the Superstore dataset, built to answer:
Which products, regions, categories, and customer segments should the business target or avoid?

The project combines exploratory data analysis, a regression model, and a fully interactive Excel dashboard.

## 📊 Dataset
[Superstore Sales Dataset (Kaggle)](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final) — ~10,000 retail transactions with Sales, Profit, Discount, Region, Category, and Segment fields.

## 🛠️ Tools Used
- **Python** (pandas, scikit-learn, matplotlib) — data cleaning, exploratory analysis, regression modeling
- **Excel** — PivotTables, interactive dashboard, conditional-formatting heatmap, slicers

## 🔍 Key Business Insights
1. **Furniture** (especially Tables & Bookcases) is dragging down overall profitability — margins near zero or negative despite strong sales volume.
2. **Heavy discounting** is the strongest driver of losses — loss-making orders carry a ~48% average discount vs ~8% on profitable orders.
3. The **Central region** underperforms every other region on profit margin.
4. **Home Office** is the highest-margin customer segment despite the smallest sales volume — an under-leveraged growth opportunity.
5. A **Random Forest regression model** (5-fold cross-validated) explains ~68% of the variance in Profit, confirming Sales and Discount as the dominant predictors.

## 🤖 Regression Modeling
Two models were built to predict Profit: Linear Regression and Random Forest.

A single train/test split initially gave a misleading negative R² due to a handful of extreme outlier orders. Switching to **5-fold cross-validation** revealed a more reliable mean R² of **0.68** for the Random Forest model — a good example of why evaluation methodology matters, not just picking a model.

## 📈 Dashboard
Built in Excel, featuring:
- KPI summary cards (Total Sales, Profit, Margin %, Orders)
- Interactive slicers (Region, Sub-Category, Segment)
- Profit by Sub-Category, Monthly Sales Trend, Top 10 Products, Profit by Segment
- A custom Profit Margin heatmap (Category × Region)

![Dashboard Screenshot](dashboard_screenshot.jpeg)

## 📁 Repository Contents
- `superstore_analysis.py` — full Python analysis and regression script
- `dashboard_screenshot.png` — Excel dashboard
## ✍️ Author
Manjusri Sunkireddy — MSc Artificial Intelligence, University of East London
