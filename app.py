import streamlit as st
import pandas as pd
import os
import uuid
from src.db_manager import DBManager
from src.inference import DiseasePredictor
from src.report_generator import generate_report
from src.train_model import train_and_save_model
from src.config import MODELS_DIR

# Initialize
st.set_page_config(page_title="AI Medical Analysis", layout="wide", page_icon="🏥")
db = DBManager()
predictor = DiseasePredictor()

# Custom CSS
st.markdown("""
    <style>
    .main {
        background-color: #f5f5f5;
    }
    .stButton>button {
        width: 100%;
    }
    .reportview-container .main .block-container{
        padding-top: 2rem;
    }
    </style>
    """, unsafe_allow_html=True)

# Sidebar
st.sidebar.title("🏥 MedAI System")
menu = st.sidebar.radio("Navigation", ["Dashboard", "Patient Registration", "AI Diagnosis", "Model Training"])

if menu == "Dashboard":
    st.title("Hospital Dashboard")
    
    col1, col2, col3 = st.columns(3)
    
    patients = db.get_all_patients()
    predictions = db.get_all_predictions()
    
    with col1:
        st.metric("Total Patients", len(patients))
    with col2:
        st.metric("Total Diagnoses", len(predictions))
    with col3:
        avg_conf = predictions['confidence'].mean() if not predictions.empty else 0
        st.metric("Avg Confidence", f"{avg_conf:.1f}%")
        
    st.subheader("Disease Distribution")
    if not predictions.empty:
        # Disease Count Chart
        disease_counts = predictions['disease_predicted'].value_counts()
        st.bar_chart(disease_counts)
        
        # Recent Activity
        st.subheader("Recent Activity")
        recent_preds = predictions.sort_values(by='prediction_date', ascending=False).head(5)
        st.dataframe(recent_preds[['patient_id', 'disease_predicted', 'confidence', 'prediction_date']])
    else:
        st.info("No diagnoses recorded yet.")
        
    st.info("System Ready. Select 'Patient Registration' to add new patients or 'AI Diagnosis' to analyze images.")

elif menu == "Patient Registration":
    st.title("Patient Registration")
    
    with st.form("patient_form"):
        name = st.text_input("Patient Name")
        age = st.number_input("Age", min_value=0, max_value=120)
        gender = st.selectbox("Gender", ["Male", "Female", "Other"])
        contact = st.text_input("Contact Number")
        notes = st.text_area("Medical Notes")
        
        submitted = st.form_submit_button("Register Patient")
        
        if submitted:
            if name:
                patient_id = str(uuid.uuid4())[:8]
                if db.add_patient(patient_id, name, age, gender, contact, notes):
                    st.success(f"Patient registered successfully! ID: {patient_id}")
                else:
                    st.error("Failed to register patient.")
            else:
                st.warning("Please enter patient name.")

elif menu == "AI Diagnosis":
    st.title("AI Disease Detection")
    
    patients = db.get_all_patients()
    if patients.empty:
        st.warning("No patients found. Please register a patient first.")
    else:
        patient_options = {row['name'] + f" ({row['patient_id']})": row['patient_id'] for _, row in patients.iterrows()}
        selected_patient_name = st.selectbox("Select Patient", list(patient_options.keys()))
        selected_patient_id = patient_options[selected_patient_name]
        
        uploaded_file = st.file_uploader("Upload Medical Image (MRI/X-Ray)", type=['jpg', 'jpeg', 'png'])
        
        if uploaded_file:
            # Save uploaded file temporarily
            temp_dir = "temp_uploads"
            os.makedirs(temp_dir, exist_ok=True)
            file_path = os.path.join(temp_dir, uploaded_file.name)
            
            with open(file_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.image(file_path, caption="Uploaded Image", use_column_width=True)
                
            with col2:
                if st.button("Analyze Image"):
                    with st.spinner("Analyzing..."):
                        disease, confidence = predictor.predict(file_path)
                        st.session_state['last_prediction'] = {
                            'disease': disease,
                            'confidence': confidence,
                            'image_path': file_path,
                            'patient_id': selected_patient_id
                        }
                        # Save result immediately
                        if disease != "Error":
                            db.save_prediction(selected_patient_id, file_path, disease, confidence)

                # Display result if available
                if 'last_prediction' in st.session_state and st.session_state['last_prediction']['image_path'] == file_path:
                    pred = st.session_state['last_prediction']
                    st.subheader("Analysis Result")
                    if pred['disease'] == "Error":
                        st.error("Prediction failed.")
                    else:
                        st.success(f"Detected: **{pred['disease']}**")
                        st.info(f"Confidence: **{pred['confidence']:.2f}%**")
                        
                        if st.button("Generate PDF Report"):
                            patient_info = db.get_patient(pred['patient_id'])
                            report_path = generate_report(
                                patient_info,
                                {'disease': pred['disease'], 'confidence': pred['confidence']},
                                pred['image_path']
                            )
                            st.success(f"Report generated!")
                            with open(report_path, "rb") as f:
                                st.download_button("Download Report", f, file_name=os.path.basename(report_path))

elif menu == "Model Training":
    st.title("Model Training Center")
    st.warning("Training a model can take significant time depending on your hardware.")
    
    if st.button("Start Training Pipeline"):
        with st.spinner("Training in progress... Check terminal for details."):
            try:
                # We run this in the same process for simplicity, but in prod it should be a background task
                train_and_save_model()
                st.success("Training completed! Model saved.")
                predictor.load_resources() # Reload model
            except Exception as e:
                st.error(f"Training failed: {e}")

