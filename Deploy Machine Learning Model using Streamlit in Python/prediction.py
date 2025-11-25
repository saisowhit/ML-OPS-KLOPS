

import streamlit as st
import pickle
import numpy as np
loaded_model=pickle.load(open('C:\Users\prativadis\OneDrive - TESSCO Technologies\Desktop\Deploy Machine Learning Model using Streamlit in Python\diabetes.pkl'),'rb')

##creating a function for prediction
def diabetes_prediction(input_data):
    input_data=(5,166,72,19,175,25.8,0.587,51)
    ## change the input data to numpy array
    input_data_as_numpy_array=np.asarray(input_data)
    ## reshape the array as we are predicting for one instance
    input_data_reshaped=input_data_as_numpy_array.reshape(1,-1)
    prediction=loaded_model.predict(input_data_reshaped)
    print(prediction)
    if (prediction[0]==0):
        return 'no diabetic'
    else:
        return 'diabetic'

def main():
    st.title('Diabetes prediction webapp')
    ## getting the input data
    Pregnancies=st.text_input("Number of pregnancies")
    Glucose=st.text_input("Number of pregnancies")
    BloodPressure=st.text_input("Number of pregnancies")
    SkinThickness=st.text_input("Number of pregnancies")
    Insulin =st.text_input("Number of pregnancies")
    BMI=st.text_input("Number of pregnancies")
    DiabetesPedigreeFunction=st.text_input("Number of pregnancies")
    Age=st.text_input("Number of pregnancies")

    diagnosis=''
    if st.button('Diabetes test result'):
        diagnosis=diabetes_prediction([Pregnancies,Glucose,BloodPressure,SkinThickness,Insulin,BMI,DiabetesPedigreeFunction,Age])

if __name__=="__main__":
    main()