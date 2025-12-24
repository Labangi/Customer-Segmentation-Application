import streamlit as st
import pandas as pd
import joblib

# Load saved model and scaler
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Customer Segmentation App")

# Input fields
age = st.number_input("Age", min_value=18, max_value=100, value=30)
income = st.number_input("Income", min_value=0, max_value=200000, value=50000)
total_spending = st.number_input("Total Spending", min_value=0, max_value=5000, value=1000)
num_web = st.number_input("Num Web Purchases", min_value=0, max_value=100, value=10)
num_store = st.number_input("Num Store Purchases", min_value=0, max_value=100, value=10)
num_web_visits = st.number_input("Num Web Visits per Month", min_value=0, max_value=50, value=5)
recency = st.number_input("Recency (days since last purchase)", min_value=0, max_value=365, value=30)

# Create input DataFrame
input_data = pd.DataFrame([[age, income, total_spending, num_web, num_store, num_web_visits, recency]],
                          columns=["Age", "Income", "Total_Spending", "NumWebPurchases",
                                   "NumStorePurchases", "NumWebVisitsMonth", "Recency"])

# Scale the data
input_scaled = scaler.transform(input_data)

#Creating a button:
if st.button("Predict Cluster"):
    cluster = kmeans.predict(input_scaled)[0] #predict the cluster
    st.success(f"The customer belongs to Cluster {cluster}")
