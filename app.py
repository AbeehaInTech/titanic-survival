import joblib
import pandas as pd
import streamlit as st

# Load your saved Linear Regression model
model = joblib.load('titanic_model.pkl')

# Webpage Title
st.title('🚢 Titanic Survival Predictor')
st.write('Enter passenger details below to predict survival:')

# User Input Boxes
pclass = st.selectbox('Ticket Class (1 = First, 2 = Second, 3 = Third)', [1, 2, 3])
sex = st.selectbox('Gender', ['Male', 'Female'])
age = st.slider('Age', 1, 80, 25)

# Convert Gender text to the exact same numbers used during training
sex_num = 0 if sex == 'Male' else 1

# Predict Button
if st.button('Predict Survival'):
# Put inputs into a table matching the training columns
  input_data = pd.DataFrame(
      [[pclass, sex_num, age]], columns=['Pclass', 'Sex', 'Age']
  )

# Get prediction from the loaded .pkl model
  prediction = model.predict(input_data)[0]

# Show result (Linear Regression outputs a decimal, so >= 0.5 means Survived)
  if prediction >= 0.5:
    st.success(f'✅ Survived! (Survival Score: {prediction:.2f})')
  else:
    st.error(f'❌ Did Not Survive (Survival Score: {prediction:.2f})')
