import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegressionCV
from PIL import Image
import streamlit as st

hd = pd.read_csv('heart_disease_data.csv')

X = hd.drop('target',axis = 1)
y= hd['target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1, random_state=2)

scaler = StandardScaler()
scaler.fit_transform(X_train)

Lr = LogisticRegressionCV()
Lr.fit(X_train, y_train)

# accuracy on training data
X_train_prediction = Lr.predict(X_train)
training_data_accuracy = accuracy_score(X_train_prediction, y_train)
# accuracy on text data
X_test_prediction = Lr.predict(X_test)
test_data_accuracy = accuracy_score(X_test_prediction, y_test)

 
 #website app
st.title("Heart Disease Prediction Model")
input_text = st.text_input('Provide comma seperated values')
seperated_text = input_text.split(',')
img = Image.open('heart.jpg')
st.image(img,width=200)

try:
    np_df= np.asarray(seperated_text,dtype=float)
    reshaped_df = np_df.reshape(1,-1)
    prediction = Lr.predict(reshaped_df)
    if prediction == 0:
        st.write("This person doesn't have a heart disease")
    else:
        st.write("This person have a heart disease")
except ValueError:
    st.write("Invalid values Try again")

st.subheader("About data")
st.write(hd)

st.subheader("Model Performance on Training Data")
st.write(training_data_accuracy)

st.subheader("Model Performance on Test Data")
st.write(test_data_accuracy)