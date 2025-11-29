## 🩺 Diabetes Risk Prediction

## 📋 Overview
This project predicts the **risk of diabetes** in individuals using clinical, lifestyle, and socio-demographic data.  
It covers the full **data analysis workflow**: data collection, cleaning, exploratory analysis, visualization, and machine learning modeling.

## 🗂 Dataset
- **Source:** Kaggle Behavioral Risk Factor Surveillance System (BRFSS)  
- **Records:** 253,680  
- **Variables:** 22 (age, BMI, blood pressure, cholesterol, smoking, physical activity, diet, general health, etc.)  

## 🛠 Methodology
1. **Data Collection** – Import the health dataset related to diabetes.
2. **Data Understanding** – Identify variables and their roles.
3. **Data Cleaning** – Handle missing values and correct inconsistencies.
4. **Exploratory Analysis** – Study distributions and key risk factors.
5. **Data Visualization** – Highlight trends and relationships between variables.
6. **Target Preparation** – Convert the multi-class target into binary: 0 = non-diabetic, 1 = prediabetic/diabetic.
7. **Train/Test Split** – Divide the data into 80% training and 20% testing sets.
8. **Class Balancing (SMOTE)** – Address class imbalance to improve model learning.
9. **Modeling** – Train a Random Forest classifier to predict diabetes risk.
10. **Model Evaluation** – Assess performance using accuracy, recall, and other metrics.
11. **Key Insights** – Identify the most influential health factors on diabetes risk.

## 📊 Results
- **Accuracy:** ~84%  
- **Recall (Non-diabetic):** > 95%  
- **Recall (At risk):** ~60%  
- **Important Predictors:** Age, BMI, blood pressure, cholesterol, physical activity, cardiovascular history  

## 🚀 Usage
1. Clone the repository:  
```bash
git clone https://github.com/hafdhiameni/diabetes_risk_prediction.git