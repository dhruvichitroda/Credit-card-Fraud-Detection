import streamlit as st
import numpy as np
import joblib

# Set page configuration
st.set_page_config(
    page_title="Credit Card Fraud Detection",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load the trained model
@st.cache_resource
def load_model():
    try:
        model = joblib.load('credit_card_model.pkl')
        return model
    except FileNotFoundError:
        st.error("Model file not found. Please run 'train_model.py' first.")
        return None

model = load_model()

# Title and Subtitle
st.title("🛡️ Credit Card Fraud Detection System")
st.markdown("""
    <style>
    .big-font {
        font-size:20px !important;
    }
    </style>
    """, unsafe_allow_html=True)
st.markdown('<p class="big-font">This web app uses a Machine Learning model to detect fraudulent credit card transactions.</p>', unsafe_allow_html=True)

# Sidebar
with st.sidebar:
    st.header("ℹ️ Project Details")
    st.info(
        """
        **Project Description:**
        This system predicts whether a credit card transaction is legitimate or fraudulent based on transaction features.
        
        **Instructions:**
        1. Enter the transaction details in the main panel.
        2. Click the 'Detect Fraud' button.
        3. View the prediction result.
        """
    )
    
    st.header("📊 Model Details")
    st.write("**Algorithm:** Logistic Regression")
    st.write("**Dataset:** Credit Card Fraud Detection Dataset (Kaggle)")
    st.write("**Features:** Time, Amount, V1-V28 (PCA Transformed)")
    
    st.divider()
    st.header("👨‍💻 Developer")
    st.write("Built with ❤️ using Streamlit")

# Main Page Sections
st.divider()

# Section 1: Transaction Input
st.subheader("📝 Transaction Details")

# Create input fields
# We need inputs for Time, V1-V28, Amount. Total 30 inputs.
# We will organize them in columns.

col1, col2, col3 = st.columns(3)

input_data = {}

with col1:
    input_data['Time'] = st.number_input("Time (Seconds since first transaction)", min_value=0.0, format="%.1f")
    input_data['V1'] = st.number_input("V1", format="%.6f")
    input_data['V2'] = st.number_input("V2", format="%.6f")
    input_data['V3'] = st.number_input("V3", format="%.6f")
    input_data['V4'] = st.number_input("V4", format="%.6f")
    input_data['V5'] = st.number_input("V5", format="%.6f")
    input_data['V6'] = st.number_input("V6", format="%.6f")
    input_data['V7'] = st.number_input("V7", format="%.6f")
    input_data['V8'] = st.number_input("V8", format="%.6f")
    input_data['V9'] = st.number_input("V9", format="%.6f")

with col2:
    input_data['V10'] = st.number_input("V10", format="%.6f")
    input_data['V11'] = st.number_input("V11", format="%.6f")
    input_data['V12'] = st.number_input("V12", format="%.6f")
    input_data['V13'] = st.number_input("V13", format="%.6f")
    input_data['V14'] = st.number_input("V14", format="%.6f")
    input_data['V15'] = st.number_input("V15", format="%.6f")
    input_data['V16'] = st.number_input("V16", format="%.6f")
    input_data['V17'] = st.number_input("V17", format="%.6f")
    input_data['V18'] = st.number_input("V18", format="%.6f")
    input_data['V19'] = st.number_input("V19", format="%.6f")

with col3:
    input_data['V20'] = st.number_input("V20", format="%.6f")
    input_data['V21'] = st.number_input("V21", format="%.6f")
    input_data['V22'] = st.number_input("V22", format="%.6f")
    input_data['V23'] = st.number_input("V23", format="%.6f")
    input_data['V24'] = st.number_input("V24", format="%.6f")
    input_data['V25'] = st.number_input("V25", format="%.6f")
    input_data['V26'] = st.number_input("V26", format="%.6f")
    input_data['V27'] = st.number_input("V27", format="%.6f")
    input_data['V28'] = st.number_input("V28", format="%.6f")
    input_data['Amount'] = st.number_input("Amount ($)", min_value=0.0, format="%.2f")

# Section 2: Prediction Button
st.markdown("---")
submit = st.button("🚨 Detect Fraud", use_container_width=True)

# Section 3: Prediction Output
if submit:
    if model:
        # Prepare input array
        # Order must match training: Time, V1-V28, Amount
        features = [
            input_data['Time'],
            input_data['V1'], input_data['V2'], input_data['V3'], input_data['V4'], input_data['V5'],
            input_data['V6'], input_data['V7'], input_data['V8'], input_data['V9'], input_data['V10'],
            input_data['V11'], input_data['V12'], input_data['V13'], input_data['V14'], input_data['V15'],
            input_data['V16'], input_data['V17'], input_data['V18'], input_data['V19'], input_data['V20'],
            input_data['V21'], input_data['V22'], input_data['V23'], input_data['V24'], input_data['V25'],
            input_data['V26'], input_data['V27'], input_data['V28'],
            input_data['Amount']
        ]
        
        features_array = np.array(features).reshape(1, -1)
        
        prediction = model.predict(features_array)
        probability = model.predict_proba(features_array)
        
        # Display results
        st.subheader("🔍 Prediction Results")
        
        if prediction[0] == 0:
            st.success("✅ Normal Transaction")
            st.write(f"Confidence: {probability[0][0] * 100:.2f}%")
            st.metric(label="Probability of being Normal", value=f"{probability[0][0]:.4f}")
        else:
            st.error("⚠️ Fraudulent Transaction Detected!")
            st.write(f"Confidence: {probability[0][1] * 100:.2f}%")
            st.metric(label="Probability of Fraud", value=f"{probability[0][1]:.4f}")
            
    else:
        st.error("Model is not loaded.")

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center; color: grey;'>
        ML Project | Credit Card Fraud Detection | Built with Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
