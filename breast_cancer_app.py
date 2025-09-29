# breast_cancer_app.py
import streamlit as st
import pandas as pd
import numpy as np
import pickle
import json

# Set page configuration
st.set_page_config(
    page_title="Breast Cancer Diagnosis",
    page_icon="🎗️",
    layout="wide"
)

# Load models and scaler
@st.cache_resource
def load_models():
    models = {}
    try:
        models['random_forest'] = pickle.load(open('breast_cancer_model_random_forest.pkl', 'rb'))
        models['xgboost'] = pickle.load(open('breast_cancer_model_xgboost.pkl', 'rb'))
        models['svm'] = pickle.load(open('breast_cancer_model_svm.pkl', 'rb'))
        scaler = pickle.load(open('breast_cancer_scaler.pkl', 'rb'))
        
        # Load feature info
        with open('breast_cancer_feature_info.json', 'r') as f:
            feature_info = json.load(f)
        
        return models, scaler, feature_info
    except Exception as e:
        st.error(f"Error loading models: {e}")
        return None, None, None

def main():
    st.title("🎗️ Breast Cancer Diagnosis Assistant")
    st.write("This app predicts the likelihood of breast cancer based on cell characteristics using machine learning.")
    
    # Load models and feature info
    models, scaler, feature_info = load_models()
    
    if models is None:
        st.error("Failed to load models. Please check if all model files are available.")
        return
    
    # Sidebar for input parameters with feature descriptions
    st.sidebar.header("Cell Characteristics Input")
    st.sidebar.info("💡 **All values range from 1-10, where 1 is normal and 10 is most abnormal**")
    
    # Create input fields with tooltips
    inputs = {}
    
    col1, col2 = st.sidebar.columns(2)
    
    with col1:
        inputs['Clump_Thickness'] = st.slider(
            "Clump Thickness", 
            min_value=1, max_value=10, value=5,
            help="Thickness of clumps in the tissue"
        )
        inputs['Uniformity_Cell_Size'] = st.slider(
            "Uniformity of Cell Size", 
            min_value=1, max_value=10, value=5,
            help="Consistency in size of epithelial cells"
        )
        inputs['Uniformity_Cell_Shape'] = st.slider(
            "Uniformity of Cell Shape", 
            min_value=1, max_value=10, value=5,
            help="Consistency in shape of epithelial cells"
        )
        inputs['Marginal_Adhesion'] = st.slider(
            "Marginal Adhesion", 
            min_value=1, max_value=10, value=5,
            help="Degree of adhesion to other cells"
        )
        inputs['Single_Epithelial_Size'] = st.slider(
            "Single Epithelial Cell Size", 
            min_value=1, max_value=10, value=5,
            help="Size of individual epithelial cells"
        )
    
    with col2:
        inputs['Bare_Nuclei'] = st.slider(
            "Bare Nuclei", 
            min_value=1, max_value=10, value=5,
            help="Presence of bare (non-surrounded) nuclei"
        )
        inputs['Bland_Chromatin'] = st.slider(
            "Bland Chromatin", 
            min_value=1, max_value=10, value=5,
            help="Texture and appearance of chromatin"
        )
        inputs['Normal_Nucleoli'] = st.slider(
            "Normal Nucleoli", 
            min_value=1, max_value=10, value=5,
            help="Presence and characteristics of nucleoli"
        )
        inputs['Mitoses'] = st.slider(
            "Mitoses", 
            min_value=1, max_value=10, value=5,
            help="Rate of cell division"
        )
    
    # Convert inputs to feature array in correct order
    feature_names = feature_info['feature_names']
    features = np.array([[inputs[feature] for feature in feature_names]])
    
    # Scale features
    features_scaled = scaler.transform(features)
    
    # Main content area
    st.header("Cell Characteristics Analysis")
    
    # Display current parameters with risk indicators
    st.subheader("Current Input Values")
    
    # Create columns for displaying parameters
    cols = st.columns(3)
    
    risk_features = ['Bare_Nuclei', 'Uniformity_Cell_Size', 'Uniformity_Cell_Shape']
    warning_features = ['Clump_Thickness', 'Marginal_Adhesion', 'Mitoses']
    
    for i, (feature, value) in enumerate(inputs.items()):
        col_idx = i % 3
        with cols[col_idx]:
            if feature in risk_features and value >= 7:
                st.metric(feature.replace('_', ' '), value, delta="High Risk", delta_color="inverse")
            elif feature in warning_features and value >= 6:
                st.metric(feature.replace('_', ' '), value, delta="Moderate Risk", delta_color="off")
            else:
                st.metric(feature.replace('_', ' '), value, delta="Normal", delta_color="normal")
    
    # Prediction section
    st.header("Diagnosis Prediction")
    
    if st.button("Analyze Diagnosis", type="primary", use_container_width=True):
        with st.spinner("Analyzing cell characteristics with AI models..."):
            # Make predictions with all models
            results = {}
            for model_name, model in models.items():
                if model_name == 'svm':
                    prediction = model.predict(features_scaled)
                    probability = model.predict_proba(features_scaled)
                else:
                    prediction = model.predict(features)
                    probability = model.predict_proba(features)
                
                results[model_name] = {
                    'prediction': prediction[0],
                    'probability': probability[0][1]  # Probability of malignant
                }
        
        # Display results
        st.subheader("Model Predictions")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.subheader("🌲 Random Forest")
            pred = results['random_forest']['prediction']
            prob = results['random_forest']['probability']
            diagnosis = "Malignant" if pred == 1 else "Benign"
            st.metric(
                label="Diagnosis", 
                value=diagnosis,
                delta=f"{prob:.1%} confidence",
                delta_color="inverse" if pred == 1 else "normal"
            )
        
        with col2:
            st.subheader("🚀 XGBoost")
            pred = results['xgboost']['prediction']
            prob = results['xgboost']['probability']
            diagnosis = "Malignant" if pred == 1 else "Benign"
            st.metric(
                label="Diagnosis", 
                value=diagnosis,
                delta=f"{prob:.1%} confidence",
                delta_color="inverse" if pred == 1 else "normal"
            )
        
        with col3:
            st.subheader("🔍 SVM")
            pred = results['svm']['prediction']
            prob = results['svm']['probability']
            diagnosis = "Malignant" if pred == 1 else "Benign"
            st.metric(
                label="Diagnosis", 
                value=diagnosis,
                delta=f"{prob:.1%} confidence",
                delta_color="inverse" if pred == 1 else "normal"
            )
        
        # Show consensus and recommendations
        st.subheader("Overall Assessment")
        malignant_count = sum(1 for result in results.values() if result['prediction'] == 1)
        total_models = len(results)
        avg_probability = np.mean([result['probability'] for result in results.values()])
        
        if malignant_count == total_models:
            st.error("🔴 **HIGH PROBABILITY OF MALIGNANCY DETECTED**")
            st.warning("""
            **Urgent Recommendations:**
            - Consult with an oncologist immediately
            - Schedule a biopsy for confirmation
            - Discuss treatment options with healthcare provider
            - Seek second opinion if desired
            """)
        elif malignant_count >= 1:
            st.warning("🟡 **SUSPICIOUS FINDINGS - FURTHER EVALUATION NEEDED**")
            st.info("""
            **Recommended Actions:**
            - Schedule follow-up examination
            - Consider additional imaging tests
            - Monitor changes regularly
            - Consult with specialist
            """)
        else:
            st.success("🟢 **LIKELY BENIGN FINDINGS**")
            st.info("""
            **Maintenance Recommendations:**
            - Continue regular breast screenings
            - Maintain healthy lifestyle
            - Perform monthly self-examinations
            - Follow up as recommended by your doctor
            """)
        
        # Risk probability gauge
        st.subheader("Malignancy Risk Probability")
        st.progress(avg_probability)
        st.write(f"Average probability of malignancy across all models: **{avg_probability:.1%}**")
        
        # Model agreement
        agreement = max(malignant_count, total_models - malignant_count) / total_models
        st.write(f"Model agreement: **{agreement:.0%}** ({malignant_count}/{total_models} models indicate {'malignancy' if malignant_count >= total_models/2 else 'benign'})")
    
    # Information section
    st.markdown("---")
    st.header("Understanding the Diagnosis")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.info("""
        **About the Analysis:**
        - Based on Wisconsin Breast Cancer Dataset
        - Uses 9 key cell characteristics
        - Employs three machine learning models
        - Provides consensus-based diagnosis
        """)
        
        st.success("""
        **Benign Characteristics:**
        - Uniform cell size and shape
        - Low clump thickness
        - Few bare nuclei
        - Normal chromatin pattern
        """)
    
    with col2:
        st.warning("""
        **Important Disclaimer:**
        This tool is for educational and informational purposes only. 
        It is NOT a substitute for professional medical diagnosis.
        Always consult with qualified healthcare professionals.
        """)
        
        st.error("""
        **Malignant Indicators:**
        - High cell uniformity abnormalities
        - Increased bare nuclei
        - Elevated mitotic rate
        - Irregular chromatin
        """)

if __name__ == "__main__":
    main()
