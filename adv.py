import pandas as pd
import numbpy as np
import matplotlib.pyplot as plt
import joblib
import streamlit as st
#Load the ML model
model = joblib.load('model.pkl', 'rb')
st.title('sales prediction app')
#input feature
TV  = st.number_input('Enter TV advertising budget', min_value=0.0)
Radio = st.number_input('Enter Radio advertising budget', min_value=0.0)
Newspaper = st.number_input('Enter Newspaper advertising budget', min_value=0.0)
#Make prediction
if st.button('Predict Sales'):
    input_data = pd.DataFrame({'TV': [TV], 'Radio': [Radio], 'Newspaper': [Newspaper]})
    prediction = model.predict(input_data)
    st.success(f'Predicted Sales: {prediction[0]:.2f}')
    
