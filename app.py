import streamlit as st
import pandas as pd
import numpy as np
import pickle
import base64

def get_binary_file_downloader_html(df):
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()  # some strings <-> bytes conversions necessary here
    href = f'<a href="data:file/csv;base64,{b64}" download="predictions.csv">Download Predictions as CSV File</a>'
    return href



st.title("Heart Disease Prediction App")
tab1, tab2, tab3 = st.tabs(["Predict", "Bulk Predict", "Model Info"])

with tab1:
    age = st.number_input("Age (years)", min_value=0, max_value=150, value=40, step=1, format="%d")
    sex = st.selectbox("Sex", options=["Male", "Female"])
    chest_pain = st.selectbox(
        "Chest Pain Type",
        options=["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"]
    )
    resting_bp = st.number_input("Resting Blood Pressure (mm Hg)", min_value=0, value=120, step=1, format="%d")
    cholesterol = st.number_input("Cholesterol (mg/dl)", min_value=0, value=200, step=1, format="%d")
    fasting_bs = st.selectbox("Fasting Blood Sugar > 120 mg/dl", options=["Yes", "No"])
    resting_ecg = st.selectbox(
        "Resting ECG",
        options=["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"]
    )
    max_hr = st.number_input("Maximum Heart Rate Achieved", min_value=0, value=150, step=1, format="%d")
    exercise_angina = st.selectbox("Exercise Induced Angina", options=["Yes", "No"])
    # fixed format string and added step
    oldpeak = st.number_input("Oldpeak (ST depression)", min_value=0.0, value=0.0, step=0.1, format="%.1f")
    st_slope = st.selectbox("Slope of the peak exercise ST segment", options=["Upsloping", "Flat", "Downsloping"])

    # convert categorical inputs to numerical (fixed mapping bugs & names)
    sex = 0 if sex == "Male" else 1
    chest_pain = ["Typical Angina", "Atypical Angina", "Non-anginal Pain", "Asymptomatic"].index(chest_pain)
    fasting_bs = 1 if fasting_bs == "Yes" else 0
    resting_ecg = ["Normal", "ST-T wave abnormality", "Left ventricular hypertrophy"].index(resting_ecg)
    exercise_angina = 1 if exercise_angina == "Yes" else 0
    st_slope = ["Upsloping", "Flat", "Downsloping"].index(st_slope)

    input_data = pd.DataFrame({
        'Age': [age],
        'Sex': [sex],
        'ChestPainType': [chest_pain],
        'RestingBP': [resting_bp],
        'Cholesterol': [cholesterol],
        'FastingBS': [fasting_bs],
        'RestingECG': [resting_ecg],
        'MaxHR': [max_hr],
        'ExerciseAngina': [exercise_angina],
        'Oldpeak': [oldpeak],
        'ST_Slope': [st_slope]
    })

    algonames = ['Random Forest','Logistic Regression']
    modelnames = ['RandomForest.pkl','LogisticR.pkl']

    predictions=[]
    def predict_heart_disease(data):
        for modelname in modelnames:
            model = pickle.load(open(modelname, 'rb'))
            prediction = model.predict(data)
            predictions.append(prediction)
        return predictions

    if st.button("Submit"):
        st.subheader("Results...:")
        st.markdown("-----------------------------")

        results = predict_heart_disease(input_data)

        for i in range(len(predictions)):
            st.subheader(algonames[i])
            if results[i][0]==0:
                st.write("No Heart Disease Detected")
            else:
                st.write("Heart Disease Detected")
            st.markdown("-----------------------------")

with tab2:
    st.title("Upload CSV file")
    st.subheader('Instructions to note before uploading the file:')
    st.info("""
1 - no NaN values allowed
2 - total 11 features/columns in this order ('Age','Sex','ChestPainType','RestingBP','Cholesterol','FastingBS','RestingECG','MaxHR','ExerciseAngina','Oldpeak','ST_Slope')
3 - Check the spellings of the feature names.
""")

    uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
    if uploaded_file is not None:
        input_data = pd.read_csv(uploaded_file)

        expected_columns = ['Age','Sex','ChestPainType','RestingBP','Cholesterol','FastingBS','RestingECG','MaxHR','ExerciseAngina','Oldpeak','ST_Slope']
        if not set(expected_columns).issubset(input_data.columns):
            st.error("Uploaded CSV does not have the required columns. Please check the instructions and try again.")
        else:
            # Make a copy to avoid touching the original
            df = input_data.copy()

            # Quick encoding (only if the uploaded file still has strings). Remove or edit mappings to match your data.
            def quick_encode(df):
                if df['Sex'].dtype == object:
                    df['Sex'] = df['Sex'].map({'M': 0, 'F': 1})
                if df['ChestPainType'].dtype == object:
                    df['ChestPainType'] = df['ChestPainType'].map({'ATA': 0, 'NAP': 1, 'ASY': 2, 'TA': 3})
                if df['RestingECG'].dtype == object:
                    df['RestingECG'] = df['RestingECG'].map({'Normal': 0, 'ST': 1, 'LVH': 2})
                if df['ExerciseAngina'].dtype == object:
                    df['ExerciseAngina'] = df['ExerciseAngina'].map({'N': 0, 'Y': 1})
                if df['ST_Slope'].dtype == object:
                    df['ST_Slope'] = df['ST_Slope'].map({'Up': 0, 'Flat': 1, 'Down': 2, 'UpSloping':0, 'Downsloping':2})
                # ensure numeric conversion
                for c in expected_columns:
                    df[c] = pd.to_numeric(df[c], errors='coerce')
                return df

            df = quick_encode(df)

            # Check for any NaNs introduced during encoding / numeric conversion
            if df[expected_columns].isnull().any().any():
                st.error("Uploaded CSV contains invalid values or NaNs after encoding/conversion. Please check the data.")
            else:
                # Load models once
                try:
                    rf_model = pickle.load(open('RandomForest.pkl','rb'))
                except Exception as e:
                    st.error(f"Failed to load RandomForest.pkl: {e}")
                    st.stop()
                try:
                    lr_model = pickle.load(open('LogisticR.pkl','rb'))
                except Exception as e:
                    st.error(f"Failed to load LogisticR.pkl: {e}")
                    st.stop()

                # Reorder columns to match the model's expected feature order (prefer feature_names_in_)
                expected_order = getattr(rf_model, "feature_names_in_", expected_columns)
                # Ensure all expected names are present
                missing = [c for c in expected_order if c not in df.columns]
                if missing:
                    st.error(f"Missing columns after processing: {missing}")
                    st.stop()
                X = df.reindex(columns=list(expected_order))

                # Batch predict (faster and avoids slicer issues)
                try:
                    df['Prediction_RF'] = rf_model.predict(X).astype(int)
                except Exception as e:
                    st.error(f"Random Forest prediction failed: {e}")
                    st.stop()

                try:
                    df['Prediction_LR'] = lr_model.predict(X).astype(int)
                except Exception as e:
                    st.error(f"Logistic Regression prediction failed: {e}")
                    st.stop()

                # Optional: map 0/1 to readable strings
                df['Prediction_RF_Label'] = df['Prediction_RF'].map({0: "No Heart Disease", 1: "Heart Disease"})
                df['Prediction_LR_Label'] = df['Prediction_LR'].map({0: "No Heart Disease", 1: "Heart Disease"})

                # Save and show results
                out_name = 'PredictedHeartRF.csv'
                df.to_csv(out_name, index=False)

                st.subheader("Predictions:")
                st.write(df)

                st.markdown(get_binary_file_downloader_html(df), unsafe_allow_html=True)
    else:
        st.info("Awaiting for CSV file to be uploaded.")

with tab3:
    import plotly.express as px
    data={'Logistic Regression':85.86,'Random Forest':89.13}
    Models = list(data.keys())
    Accuracy = list(data.values())

    df = pd.DataFrame(list(zip(Models, Accuracy)),columns=['Models','Accuracy'])

    fig=px.bar(df,x='Models',y='Accuracy',color='Accuracy',title='Model Accuracy Comparison',text='Accuracy')
    st.plotly_chart(fig)

