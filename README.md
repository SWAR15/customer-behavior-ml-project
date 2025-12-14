# Customer Behavior ML Project

## Overview
This project analyzes e-commerce customer behavior using machine learning. The main goal is to predict the **total spend** of a customer based on demographic and shopping behavior data.

## Dataset
- **Source:** CSV file `E-commerce Customer Behavior - Sheet1.csv`
- **Columns include:**
  - Customer ID
  - Gender
  - Age
  - City
  - Membership Type
  - Total Spend
  - Items Purchased
  - Average Rating
  - Discount Applied

## Tools & Technologies
- Python
- Pandas
- Matplotlib & Seaborn
- Scikit-learn
- RandomForestRegressor for prediction

## Steps
1. **Data Loading & Cleaning** – Loaded CSV and removed missing values.
2. **Encoding Categorical Variables** – Converted text data into numeric using LabelEncoder.
3. **Exploratory Data Analysis** – Created correlation heatmaps and checked data statistics.
4. **Model Training** – Split data into training/testing sets and trained RandomForestRegressor.
5. **Prediction & Evaluation** – Evaluated model using MAE and R² score.

## Results
- **MAE (Mean Absolute Error):** Shows average prediction error
- **R² Score:** Measures model accuracy
- Actual vs Predicted values can be seen in output

## How to Run
1. Clone the repository
```bash
git clone https://github.com/SWAR15/customer-behavior-ml-project.git
