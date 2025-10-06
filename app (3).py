import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title='Cheese Vegetarian Classifier', layout='centered')
st.title('Cheese Vegetarian Classifier — Demo')

st.write('This app loads the model saved by the notebook (model.joblib). Run the notebook and create model.joblib before using the app.')


try:
    model = joblib.load('model.joblib')
except Exception as e:
    st.error('model.joblib not found. Please run notebook.ipynb to train and save model.joblib before running this app.')
    st.stop()

# minimal UI: the exact feature names must match the notebook's features
st.header('Input features')
# Example numeric input (if fat exists)
fat = st.number_input('Fat (if available, numeric)', value=30.0, format='%.2f')
milk = st.selectbox('Milk type (if available)', options=['Cow','Goat','Sheep','Buffalo','Unknown'])
texture = st.selectbox('Texture (if available)', options=['Soft','Semi-Soft','Firm','Hard','Unknown'])

# Build data frame - the column names must match columns used in notebook
input_df = pd.DataFrame([{ 'fat': fat, 'milk': milk, 'texture': texture }])

st.subheader('Input preview')
st.write(input_df)

if st.button('Predict'):
    try:
        proba = model.predict_proba(input_df)[0,1]
        st.metric('Predicted probability (vegetarian)', f'{proba:.3f}')

        # SHAP local explanation (if tree model)
        pre = model.named_steps['preproc']
        clf = model.named_steps['clf']
        Xp = pre.transform(input_df)
        explainer = shap.TreeExplainer(clf)
        sv = explainer.shap_values(Xp)
        st.write('SHAP explanation (local)')
        shap.plots._waterfall.waterfall_legacy(explainer.expected_value[1], sv[1][0])
        st.pyplot(bbox_inches='tight')
    except Exception as e:
        st.error('Error during prediction: '+str(e))
