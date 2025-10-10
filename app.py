import streamlit as st
import joblib
import numpy as np


st.title("Prédiction du Risque de Diabète")
st.write("Entrez vos informations médicales ci-dessous:")


model = joblib.load('best_model_gradient_boosting.pkl')


st.subheader("Vos Informations")

pregnancies = st.number_input("Nombre de pregnancies", 0, 20, 1)
glucose = st.number_input("Glucose (mg/dL)", 0, 300, 120)
blood_pressure = st.number_input("blood_pressure (mm Hg)", 0, 200, 70)
skin_thickness = st.number_input("skin_thickness(mm)", 0, 100, 20)
insulin = st.number_input("Insuline (μU/mL)", 0, 900, 80)
bmi = st.number_input("bmi (kg/m²)", 0.0, 70.0, 25.0)
dpf = st.number_input("Fonction de pedigree du diabète", 0.0, 3.0, 0.5)
age = st.number_input("Âge (années)", 1, 120, 30)


if st.button("Analyser"):
    
  
    input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, 
                            insulin, bmi, dpf, age]])
    

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0]
    
  
    st.subheader("Résultat:")
    
    if prediction == 1:
        st.error(" Risque Élevé de Diabète")
        st.write(f"Probabilité: {probability[1]*100:.1f}%")
        st.write(" Consultez un médecin")
    else:
        st.success(" Risque Faible de Diabète")
        st.write(f"Probabilité: {probability[0]*100:.1f}%")
        st.write(" Continuez vos bonnes habitudes")