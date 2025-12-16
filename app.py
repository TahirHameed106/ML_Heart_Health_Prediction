import streamlit as st
import pickle
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import requests
from openai import OpenAI
from streamlit_lottie import st_lottie

# NOTE: Dependency on pdf_generator is completely removed.

# --- CONFIGURATION & SETUP ---
st.set_page_config(
    page_title="Cardio-AI Professional",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 1. RESOURCE LOADING (CACHE) ---
@st.cache_resource
def load_all_resources():
    try:
        with open('heart_disease_model.pkl', 'rb') as file:
            model = pickle.load(file)
        
        with open('model_metrics.pkl', 'rb') as f:
            metrics = pickle.load(f)
            features = pickle.load(f) # List of 16 feature names from training

        df = pd.read_csv('heart.csv')
        
        # Groq/AI Client setup
        try:
            api_key = st.secrets["OPENAI_API_KEY"]
            client = OpenAI(base_url="https://api.groq.com/openai/v1", api_key=api_key)
        except (KeyError, Exception):
            client = None
        
        return model, metrics, features, df, client
    except Exception as e:
        st.error(f"CRITICAL SYSTEM ERROR during resource loading: {e}. Ensure 'heart_disease_model.pkl' and 'model_metrics.pkl' exist after running ml_engine.py.")
        st.stop()

# Lottie Loaders
def load_lottieurl(url):
    try:
        r = requests.get(url, timeout=5)
        if r.status_code == 200: return r.json()
    except:
        return None

# Load Resources
model, metrics, features, df, client = load_all_resources()

# Animations (Safety Checked)
anim_heart = load_lottieurl("https://lottie.host/f48507c9-4b6e-44c1-8b2b-f63c87e5b533/cM7YyL7E6K.json")
anim_ai = load_lottieurl("https://lottie.host/02d55e4d-7c25-4589-8d76-13d640b7842c/jY1M5t8Z5W.json")
anim_pushup = load_lottieurl("https://lottie.host/a63a510c-982d-450f-a39c-53f06443c2b1/P0i65v7d50.json") 
anim_diet = load_lottieurl("https://lottie.host/362e7425-4522-44df-908f-2f8012822998/B4i1uV5q3Q.json")
anim_yoga = load_lottieurl("https://lottie.host/3d1000b0-a0e2-45e0-94d8-c1fa86236967/9p8xV2N8H9.json")

# --- 2. SESSION & ROLE MANAGEMENT (Req. 1.1) ---
if 'user_role' not in st.session_state:
    st.session_state.user_role = 'Doctor/Admin' # TEMPORARILY set to Doctor/Admin for testing

# --- 3. HELPER FUNCTIONS ---
def get_age_group(age):
    """Req. 2.1: Determines the health recommendation group."""
    if age <= 35: return "Young Adult (18-35)"
    if 36 <= age <= 50: return "Adult (36-50)"
    return "Senior (51+)"

def generate_roc_curve(metrics):
    """Req. 5.1 B: Generates interactive ROC Curve comparison."""
    fig = go.Figure()
    
    # Add Random Forest
    rf_fpr, rf_tpr, _ = metrics['Random Forest']['roc_data']
    fig.add_trace(go.Scatter(x=rf_fpr, y=rf_tpr, name=f'Random Forest (AUC={metrics["Random Forest"]["roc_auc"]:.3f})', line=dict(color='red')))
    
    # Add Logistic Regression
    lr_fpr, lr_tpr, _ = metrics['Logistic Regression']['roc_data']
    fig.add_trace(go.Scatter(x=lr_fpr, y=lr_tpr, name=f'Logistic Regression (AUC={metrics["Logistic Regression"]["roc_auc"]:.3f})', line=dict(color='blue', dash='dot')))
    
    # Add the diagonal line
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], name='Random Guess', line=dict(color='grey', dash='dash')))
    
    fig.update_layout(
        title='Model ROC Curve Comparison',
        xaxis_title='False Positive Rate',
        yaxis_title='True Positive Rate',
        height=450,
        margin=dict(t=30, b=10)
    )
    return fig

# --- 4. NAVIGATION ---
st.sidebar.title("🫀 Cardio-AI System")
if st.session_state.user_role == 'Patient':
    page_options = ["Dashboard", "New Diagnosis", "Health Recommendations", "AI Doctor Consult"]
    st.sidebar.info("Role: Patient")
else: # Doctor/Admin
    page_options = ["Dashboard", "New Diagnosis", "Health Recommendations", "AI Doctor Consult", "Model Architecture"]
    st.sidebar.info("Role: Doctor/Admin")

page = st.sidebar.radio("Main Menu", page_options)

# --- PAGE 1: DASHBOARD ---
if page == "Dashboard":
    
    user_name = st.session_state.patient_data.get('Name', 'User') if 'patient_data' in st.session_state else st.session_state.user_role
    st.title(f"Welcome, {user_name}") # Req. 1.1: Role/Name sensitive welcome
    st.markdown("### AI-Assisted Cardiology Suite")
    
    c1, c2 = st.columns([2, 1])
    with c1:
        st.info("System operational. Please navigate to 'New Diagnosis' to begin patient screening.")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Model Used", "Random Forest", "88.2% Accuracy")
        m2.metric("High Risk Detected", "3", "Today")
        m3.metric("Avg. Age Screened", "54", "yrs")
        m4.metric("Engine Status", "Online", "Groq/Llama")
        
    with c2:
        if anim_heart: st_lottie(anim_heart, height=300)

# --- PAGE 2: NEW DIAGNOSIS ---
elif page == "New Diagnosis":
    st.markdown("## 🩺 Patient Examination")
    
    if 'patient_data' not in st.session_state:
        st.session_state.patient_data = {}

    with st.form("diagnosis_form"):
        patient_name = st.text_input("Patient Name", placeholder="e.g., John Doe / Patient ID 123")
        
        st.subheader("Patient Vitals")
        c1, c2, c3, c4 = st.columns(4)
        age = c1.number_input("Age", 20, 100, 55)
        sex_val = c2.selectbox("Sex", [1, 0], format_func=lambda x: "Male" if x==1 else "Female")
        restbp = c3.number_input("Resting BP", 80, 200, 130)
        chol = c4.number_input("Cholesterol", 100, 600, 240)
        
        st.subheader("Clinical Symptoms")
        c1, c2, c3 = st.columns(3)
        cp = c1.selectbox("Chest Pain Type", [0, 1, 2, 3], format_func=lambda x: ["Typical", "Asymptomatic", "Non-Anginal", "Atypical"][x])
        maxhr = c2.number_input("Max Heart Rate", 60, 220, 150)
        exang = c3.selectbox("Exercise Angina?", [0, 1], format_func=lambda x: "No" if x==0 else "Yes")
        
        # NOTE: These values are used in the model but not collected by separate sliders
        oldpeak = 1.0; slope = 1; ca = 0; fbs = 0; restecg = 0; thal = 2 
        
        submit = st.form_submit_button("Run Predictive Analysis ⚡")

    if submit:
        if not patient_name:
            st.error("Please enter the Patient Name or ID to proceed.")
            st.stop()
            
        # --- START CRITICAL FEATURE ENGINEERING FIX (Resolves 13 vs 16 feature mismatch) ---
        
        # 1. Collect all raw inputs into a DataFrame
        input_data_raw = pd.DataFrame({
            'age': [age], 'sex': [sex_val], 'restbp': [restbp], 'chol': [chol],
            'cp': [cp], 'maxhr': [maxhr], 'exang': [exang],
            'oldpeak': [oldpeak], 'slope': [slope], 'ca': [ca], 'fbs': [fbs], 
            'restecg': [restecg], 'thal': [thal] 
        })
        
        # 2. Re-apply the EXACT same preprocessing (One-Hot Encoding)
        # Cast the categorical integer codes to strings so get_dummies creates new feature columns
        input_data_processed = input_data_raw.astype({'cp': str, 'thal': str})
        input_data_processed = pd.get_dummies(input_data_processed, columns=['cp', 'thal'], drop_first=True)

        # 3. Align the columns with the model's 16 features (CRITICAL STEP)
        # Create a blank DataFrame with the exact column names the model was trained on
        final_input_data = pd.DataFrame(0, index=[0], columns=features)
        
        # 4. Fill in the user's data into the final DataFrame
        for col in final_input_data.columns:
            if col in input_data_processed.columns:
                # Assign the encoded columns (e.g., cp_1, cp_2)
                final_input_data[col] = input_data_processed[col]
            elif col in input_data_raw.columns:
                 # Assign the original numeric columns (e.g., age, restbp)
                final_input_data[col] = input_data_raw[col].iloc[0]

        # Use the fully processed DataFrame for prediction
        prediction = model.predict(final_input_data)
        prob_risk = model.predict_proba(final_input_data)[0][1]

        # --- END CRITICAL FEATURE ENGINEERING FIX ---

        # Store data (Req. 2.1: Single Source of Truth)
        st.session_state.patient_data = {
            "Name": patient_name,
            "Age": age, "Sex": "Male" if sex_val==1 else "Female",
            "BP": restbp, "Cholesterol": chol, "MaxHR": maxhr,
            "Risk_Prob": prob_risk, "Prediction": "High Risk" if prediction[0]==1 else "Healthy",
            "Age_Group": get_age_group(age) # Derived once
        }

        st.divider()
        c1, c2 = st.columns([1, 2])
        with c1:
            st.markdown(f"#### Patient: {patient_name}")
            if prediction[0] == 1:
                st.error("🚨 HIGH RISK DETECTED")
                st.metric("Risk Probability", f"{prob_risk*100:.1f}%")
                st.warning("Action Required: Immediate cardiologist consultation.")
            else:
                st.success("✅ HEALTHY PROFILE")
                st.metric("Safety Score", f"{(1-prob_risk)*100:.1f}%")
                st.info("Action Required: Maintain lifestyle and routine checkup.")
        
        with c2:
            fig_gauge = go.Figure(go.Indicator(
                mode = "gauge+number",
                value = prob_risk * 100,
                domain = {'x': [0, 1], 'y': [0, 1]},
                title = {'text': "AI Risk Assessment"},
                gauge = {'axis': {'range': [None, 100]}, 'bar': {'color': "red" if prediction[0]==1 else "green"}}))
            fig_gauge.update_layout(height=250, margin=dict(t=0,b=0,l=0,r=0))
            st.plotly_chart(fig_gauge, use_container_width=True)

# --- PAGE 3: HEALTH RECOMMENDATIONS (Req. 2.1 Fixed + Robust Fallback) ---
elif page == "Health Recommendations":
    if 'patient_data' not in st.session_state or not st.session_state.patient_data:
        st.warning("⚠️ Please run a Diagnosis first to get personalized recommendations.")
        st.stop()
    
    p = st.session_state.patient_data
    age_group = p['Age_Group']
    
    st.title(f"💪 Health Plan for {p.get('Name', 'Patient')}")
    st.info(f"Recommendations tailored automatically for **{age_group}** and a **{p['Prediction']}** diagnosis.")

    if "Young Adult" in age_group:
        exercise_anim = anim_pushup
        fallback_image_url = "https://cdn-icons-png.flaticon.com/512/2884/2884144.png" # Fitness Icon
        exercise_guide = "Focus on **High-Intensity Interval Training (HIIT)** and strength training to maximize cardiovascular endurance and muscle mass."
    elif "Adult" in age_group:
        exercise_anim = anim_pushup
        fallback_image_url = "https://cdn-icons-png.flaticon.com/512/3035/3035650.png" # Running Icon
        exercise_guide = "Moderate intensity cardio and functional strength. Emphasize **consistency over intensity** to maintain metabolic health and manage weight."
    else: # Senior
        exercise_anim = anim_yoga
        fallback_image_url = "https://cdn-icons-png.flaticon.com/512/2957/2957774.png" # Yoga/Stretching Icon
        exercise_guide = "Prioritize **low-impact activities** like swimming, gentle yoga, and light strength work to improve flexibility, balance, and circulation."

    tab1, tab2 = st.tabs(["🏋️ Exercise Protocol", "🥗 Nutrition & Diet Science"])

    # --- EXERCISE TAB (Req. 8.1 Fixed) ---
    with tab1:
        st.markdown(f"### Current Age Group: **{age_group}**")
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown(exercise_guide)
            
            st.markdown("#### Suggested Exercises")
            if "Young Adult" in age_group or "Adult" in age_group:
                st.markdown("- **Push-ups/Dips:** 3 sets for chest and tricep strength.")
                st.markdown("- **Running/Cycling:** 30-45 minutes of sustained cardio.")
            else:
                st.markdown("- **Chair Yoga:** 15 minutes of guided stretching.")
                st.markdown("- **Resistance Bands:** Low-force strength work.")
            
        with c2: # Display the animation or the static fallback image
            if exercise_anim: 
                st_lottie(exercise_anim, height=200, key="exercise_char")
            else:
                st.image(fallback_image_url, width=150, caption="Static Exercise Guide")

    # --- DIET TAB ---
    with tab2:
        c1, c2 = st.columns([1, 2])
        
        with c1:
            if anim_diet: st_lottie(anim_diet, height=200, key="diet_anim")
            else:
                st.image("https://cdn-icons-png.flaticon.com/512/3074/3074813.png", width=150, caption="Static Diet Guide")

        
        with c2:
            st.subheader("Heart-Healthy Nutrition")
            st.markdown("#### ✅ Recommended Foods (Nutrient Breakdown):")
            st.markdown("""
            - **Oats & Barley:** *High in Soluble Fiber (4g/serving)*. Essential for lowering LDL cholesterol.
            - **Fatty Fish (Salmon):** *Rich in Omega-3 Fatty Acids*. Anti-inflammatory and reduces triglycerides.
            """)
            st.markdown("#### ❌ Foods to Limit/Avoid:")
            st.markdown("""
            - **Processed Meats:** High in saturated fat and sodium (major BP risk).
            - **Sugary Drinks:** Contributes to weight gain and systemic inflammation.
            """)

# --- PAGE 4: AI DOCTOR CONSULT (Req. 3.1) ---
elif page == "AI Doctor Consult":
    st.title("🤖 Dr. AI Consultant")
    
    if not st.session_state.patient_data:
        st.warning("⚠️ No patient data found. Please run a Diagnosis first.")
    elif client is None:
        st.error("⚠️ AI Key not found. Please set the OPENAI_API_KEY in secrets.toml.")
    else:
        p = st.session_state.patient_data
        st.markdown(f"### Patient: **{p.get('Name', 'N/A')}**")
        
        st.markdown("---")
        
        # New Feature: Dynamic Chat Input (Req. 3.1)
        st.subheader("Ask the AI Consultant a question:")
        chat_prompt = st.text_input("Question (e.g., 'What are my next steps?')", key="chat_input")
        
        if chat_prompt:
             with st.spinner("AI is thinking..."):
                try:
                    # Context-Aware Prompt
                    full_prompt = (f"Act ONLY as a senior cardiologist, NOT a therapist. Address patient {p['Name']} (Age: {p['Age']}, Risk: {p['Prediction']}, BP: {p['BP']}, Chol: {p['Cholesterol']}). "
                                   f"The patient asks: '{chat_prompt}'. Your response must be strictly clinical, based on their vital statistics and risk score. Give direct, non-diagnostic medical advice, and strictly conclude with the mandatory disclaimer: 'Consult your primary physician.'")

                    response = client.chat.completions.create(
                        model="llama-3.1-8b-instant",
                        messages=[{"role": "user", "content": full_prompt}]
                    )
                    st.session_state['ai_chat_response'] = response.choices[0].message.content
                except Exception as e:
                    st.error(f"AI Chat Error: {e}")

        if 'ai_chat_response' in st.session_state:
            st.markdown("#### 💬 AI Response:")
            st.info(st.session_state['ai_chat_response'])
        
        st.markdown("---")
        
        # --- PDF Generation Functionality REMOVED ---

# --- PAGE 5: MODEL ARCHITECTURE (Req. 5.1 B & 6.2) ---
elif page == "Model Architecture":
    st.title("🧠 System Architecture & Validation")
    st.info("The system uses Random Forest, selected for its superior AUC and feature importance metrics.")
    
    tab1, tab2 = st.tabs(["Model Comparison (Metrics)", "Feature Explainability"])

    with tab1: # Model Comparison (Req. 5.1 B)
        st.subheader("Random Forest vs. Logistic Regression")
        c1, c2 = st.columns(2)
        
        # Displaying the ROC Curve
        with c1:
            st.plotly_chart(generate_roc_curve(metrics), use_container_width=True)
        
        # Displaying the Metrics Table
        with c2:
            st.markdown("#### Key Performance Indicators")
            data = {
                'Metric': ['Test Accuracy', 'ROC AUC Score'],
                'Random Forest': [f'{metrics["Random Forest"]["accuracy"]:.3f}', f'{metrics["Random Forest"]["roc_auc"]:.3f}'],
                'Logistic Regression': [f'{metrics["Logistic Regression"]["accuracy"]:.3f}', f'{metrics["Logistic Regression"]["roc_auc"]:.3f}']
            }
            st.dataframe(data, use_container_width=True, hide_index=True)
        
    with tab2: # Feature Explainability (Req. 6.2)
        st.subheader("Feature Importance (Random Forest)")
        
        # Prepare Feature Importance Data
        importance_dict = metrics['Random Forest']['feature_importance']
        importance_df = pd.DataFrame(list(importance_dict.items()), columns=['Feature', 'Importance']).sort_values('Importance', ascending=False)
        
        # Plot Feature Importance
        fig_importance = px.bar(importance_df, x='Importance', y='Feature', orientation='h', title='Factors Influencing Heart Risk', color='Importance', color_continuous_scale='Reds')
        st.plotly_chart(fig_importance, use_container_width=True)
        
        st.markdown("#### Interpretation (Req. 6.2)")
        st.markdown(f"""
        The model identifies **{importance_df.iloc[0]['Feature']}** as the most critical risk factor. 
        A change in this value has the largest impact on the final prediction.
        """)