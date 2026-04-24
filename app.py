import pickle
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler

model = pickle.load(open('hr_attrition.pkl', 'rb'))

scaler = StandardScaler()

st.title("HR Employee Attrition Prediction App")

age = st.number_input('Age', min_value=18, max_value=65, value=30)
monthly_income = st.number_input('Monthly Income', min_value=1000, max_value=20000, value=5000)
total_working_years = st.number_input('Total Working Years', min_value=0, max_value=50, value=10)
years_at_company = st.number_input('Years at Company', min_value=0, max_value=40, value=5)

# Create dataframe with exact column names from training
input_features = pd.DataFrame({
    'Age': [age],
    'MonthlyIncome': [monthly_income],
    'TotalWorkingYears': [total_working_years],
    'YearsAtCompany': [years_at_company]
})

# Scale the features using StandardScaler
input_features_scaled = input_features.copy()
input_features_scaled[['Age', 'MonthlyIncome', 'TotalWorkingYears', 'YearsAtCompany']] = scaler.fit_transform(input_features)

if st.button('Predict Attrition'):
    predictions = model.predict(input_features_scaled)
    prediction_prob = model.predict_proba(input_features_scaled)
    
    if predictions[0] == 1:
        result = "Yes - Employee is likely to leave"
        probability = round(prediction_prob[0][1] * 100, 2)
    else:
        result = "No - Employee is likely to stay"
        probability = round(prediction_prob[0][0] * 100, 2)
    
    st.success(f'Attrition Prediction: {result}')
    