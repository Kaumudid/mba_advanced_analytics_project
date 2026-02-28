# ============================================================
# FILE: app.py
# Telecom Customer Churn Prediction - Multi-Model Dashboard
# Run: streamlit run app.py
# ============================================================

import streamlit as st

# MUST BE FIRST STREAMLIT COMMAND
st.set_page_config(
    page_title="Telecom Churn Predictor",
    page_icon="📱",
    layout="wide"
)

import joblib
import numpy as np
import pandas as pd
import os
import sys

# Try importing onnxruntime
try:
    import onnxruntime as rt
    ONNX_AVAILABLE = True
except ImportError:
    ONNX_AVAILABLE = False


# ============================================================
# LOAD ALL MODELS AND SCALERS
# ============================================================
@st.cache_resource
def load_models_and_scalers():
    """Load all saved models and scalers."""

    sklearn_models = {}
    onnx_models = {}
    scalers = {}

    # --- ONNX models (tree-based — version independent) ---
    onnx_files = {
        'Decision Tree': 'decision_tree.onnx',
        'Random Forest': 'random_forest.onnx',
        'AdaBoost': 'adaboost.onnx'
    }

    if ONNX_AVAILABLE:
        for name, filename in onnx_files.items():
            if os.path.exists(filename):
                try:
                    session = rt.InferenceSession(filename)
                    onnx_models[name] = session
                except Exception as e:
                    st.warning(f"Could not load ONNX {name}: {e}")
            else:
                pkl_name = filename.replace('.onnx', '.pkl')
                if os.path.exists(pkl_name):
                    try:
                        sklearn_models[name] = joblib.load(pkl_name)
                    except Exception as e:
                        st.warning(f"Could not load {name}: {e}")
    else:
        for name, filename in onnx_files.items():
            pkl_name = filename.replace('.onnx', '.pkl')
            if os.path.exists(pkl_name):
                try:
                    sklearn_models[name] = joblib.load(pkl_name)
                except Exception as e:
                    st.warning(f"Could not load {name}: {e}")

    # --- Sklearn models (NB, KNN, SVM) ---
    pkl_files = {
        'Gaussian NB': 'gaussian_nb.pkl',
        'KNN': 'knn.pkl',
        'SVM Linear': 'svm_linear.pkl',
        'SVM RBF': 'svm_rbf.pkl',
        'SVM Polynomial': 'svm_poly.pkl'
    }

    for name, filename in pkl_files.items():
        if os.path.exists(filename):
            try:
                sklearn_models[name] = joblib.load(filename)
            except Exception as e:
                st.warning(f"Could not load {name}: {e}")

    # --- Scalers (FIXED: "scaler" not "scalar") ---
    scaler_files = {
        'nb': 'scaler_nb.pkl',
        'knn': 'scaler_knn.pkl',
        'svm': 'scaler_svm.pkl'
    }

    for name, filename in scaler_files.items():
        if os.path.exists(filename):
            try:
                scalers[name] = joblib.load(filename)
            except Exception as e:
                st.warning(f"Could not load scaler {name}: {e}")

    return sklearn_models, onnx_models, scalers


# ============================================================
# FEATURE ENGINEERING
# ============================================================
def preprocess_input(user_input):
    """Convert raw user inputs into 30-column feature vector."""

    features = {}

    # Numerical / binary
    features['tenure'] = int(user_input['tenure'])
    features['PhoneService'] = int(user_input['PhoneService'])
    features['PaperlessBilling'] = int(user_input['PaperlessBilling'])
    features['MonthlyCharges'] = float(user_input['MonthlyCharges'])
    features['TotalCharges'] = float(user_input['TotalCharges'])
    features['SeniorCitizen'] = int(user_input['SeniorCitizen'])
    features['Partner'] = int(user_input['Partner'])
    features['Dependents'] = int(user_input['Dependents'])

    # Contract
    features['Contract_One year'] = (user_input['Contract'] == 'One year')
    features['Contract_Two year'] = (user_input['Contract'] == 'Two year')

    # PaymentMethod
    features['PaymentMethod_Credit card (automatic)'] = (
        user_input['PaymentMethod'] == 'Credit card (automatic)')
    features['PaymentMethod_Electronic check'] = (
        user_input['PaymentMethod'] == 'Electronic check')
    features['PaymentMethod_Mailed check'] = (
        user_input['PaymentMethod'] == 'Mailed check')

    # gender
    features['gender_Male'] = (user_input['gender'] == 'Male')

    # InternetService
    features['InternetService_Fiber optic'] = (
        user_input['InternetService'] == 'Fiber optic')
    features['InternetService_No'] = (
        user_input['InternetService'] == 'No')

    # MultipleLines
    features['MultipleLines_No'] = (user_input['MultipleLines'] == 'No')
    features['MultipleLines_Yes'] = (user_input['MultipleLines'] == 'Yes')

    # OnlineSecurity
    features['OnlineSecurity_No'] = (user_input['OnlineSecurity'] == 'No')
    features['OnlineSecurity_Yes'] = (user_input['OnlineSecurity'] == 'Yes')

    # OnlineBackup
    features['OnlineBackup_No'] = (user_input['OnlineBackup'] == 'No')
    features['OnlineBackup_Yes'] = (user_input['OnlineBackup'] == 'Yes')

    # DeviceProtection
    features['DeviceProtection_No'] = (user_input['DeviceProtection'] == 'No')
    features['DeviceProtection_Yes'] = (user_input['DeviceProtection'] == 'Yes')

    # TechSupport
    features['TechSupport_No'] = (user_input['TechSupport'] == 'No')
    features['TechSupport_Yes'] = (user_input['TechSupport'] == 'Yes')

    # StreamingTV
    features['StreamingTV_No'] = (user_input['StreamingTV'] == 'No')
    features['StreamingTV_Yes'] = (user_input['StreamingTV'] == 'Yes')

    # StreamingMovies
    features['StreamingMovies_No'] = (user_input['StreamingMovies'] == 'No')
    features['StreamingMovies_Yes'] = (user_input['StreamingMovies'] == 'Yes')

    features_df = pd.DataFrame([features])

    # Correct dtypes
    int_cols = ['tenure', 'PhoneService', 'PaperlessBilling',
                'SeniorCitizen', 'Partner', 'Dependents']
    float_cols = ['MonthlyCharges', 'TotalCharges']
    bool_cols = [c for c in features_df.columns if c not in int_cols + float_cols]

    for col in int_cols:
        features_df[col] = features_df[col].astype('int64')
    for col in float_cols:
        features_df[col] = features_df[col].astype('float64')
    for col in bool_cols:
        features_df[col] = features_df[col].astype('bool')

    return features_df


# ============================================================
# PREDICTION FUNCTIONS
# ============================================================
def predict_onnx(session, features_df):
    """Make prediction using ONNX model."""
    input_name = session.get_inputs()[0].name
    input_data = features_df.values.astype(np.float32)

    outputs = session.run(None, {input_name: input_data})

    prediction = int(outputs[0][0])
    prob_dict = outputs[1][0]
    prob_no_churn = float(prob_dict.get(0, 0))
    prob_churn = float(prob_dict.get(1, 0))

    return prediction, prob_no_churn, prob_churn


def predict_sklearn(model, features_df, scaler=None):
    """Make prediction using sklearn model."""
    if scaler is not None:
        input_data = scaler.transform(features_df)
    else:
        input_data = features_df.values

    prediction = int(model.predict(input_data)[0])
    probability = model.predict_proba(input_data)[0]
    prob_no_churn = float(probability[0])
    prob_churn = float(probability[1])

    return prediction, prob_no_churn, prob_churn


def get_all_predictions(features_df, sklearn_models, onnx_models, scalers):
    """Run prediction on all models."""

    scaler_mapping = {
        'Decision Tree': None,
        'Random Forest': None,
        'AdaBoost': None,
        'Gaussian NB': 'nb',
        'KNN': 'knn',
        'SVM Linear': 'svm',
        'SVM RBF': 'svm',
        'SVM Polynomial': 'svm'
    }

    results = []

    # ONNX predictions
    for model_name, session in onnx_models.items():
        try:
            prediction, prob_no_churn, prob_churn = predict_onnx(
                session, features_df)
            results.append({
                'Model': model_name,
                'Prediction': prediction,
                'Prediction_Label': 'Churn' if prediction == 1 else 'No Churn',
                'Prob_No_Churn': round(prob_no_churn * 100, 2),
                'Prob_Churn': round(prob_churn * 100, 2),
                'Confidence': round(max(prob_no_churn, prob_churn) * 100, 2)
            })
        except Exception as e:
            results.append({
                'Model': model_name,
                'Prediction': -1,
                'Prediction_Label': f'Error: {str(e)[:80]}',
                'Prob_No_Churn': 0,
                'Prob_Churn': 0,
                'Confidence': 0
            })

    # Sklearn predictions
    for model_name, model in sklearn_models.items():
        try:
            scaler_key = scaler_mapping.get(model_name)
            scaler = scalers.get(scaler_key) if scaler_key else None
            prediction, prob_no_churn, prob_churn = predict_sklearn(
                model, features_df, scaler)
            results.append({
                'Model': model_name,
                'Prediction': prediction,
                'Prediction_Label': 'Churn' if prediction == 1 else 'No Churn',
                'Prob_No_Churn': round(prob_no_churn * 100, 2),
                'Prob_Churn': round(prob_churn * 100, 2),
                'Confidence': round(max(prob_no_churn, prob_churn) * 100, 2)
            })
        except Exception as e:
            results.append({
                'Model': model_name,
                'Prediction': -1,
                'Prediction_Label': f'Error: {str(e)[:80]}',
                'Prob_No_Churn': 0,
                'Prob_Churn': 0,
                'Confidence': 0
            })

    return pd.DataFrame(results)


# ============================================================
# MAIN APP
# ============================================================
def main():

    sklearn_models, onnx_models, scalers = load_models_and_scalers()
    total_models = len(sklearn_models) + len(onnx_models)

    # --- TITLE ---
    st.title("📱 Telecom Customer Churn Prediction")
    st.markdown("### Multi-Model Inference Dashboard")
    st.markdown(f"**Models Loaded:** {total_models} | "
                f"**ONNX Models:** {len(onnx_models)} | "
                f"**Sklearn Models:** {len(sklearn_models)} | "
                f"**Scalers:** {len(scalers)}")
    st.markdown("---")

    # =============================================
    # SIDEBAR: USER INPUTS
    # =============================================
    st.sidebar.header("📋 Customer Information")

    customer_id = st.sidebar.text_input(
        "Customer ID", value="0000-XXXXX",
        help="Just for reference. Not used in prediction.")

    st.sidebar.markdown("---")

    # Demographics
    st.sidebar.subheader("👤 Demographics")
    gender = st.sidebar.selectbox("Gender", ['Male', 'Female'])
    senior_citizen = st.sidebar.selectbox(
        "Senior Citizen", [0, 1],
        format_func=lambda x: f"{x} ({'Yes' if x == 1 else 'No'})")
    partner = st.sidebar.selectbox(
        "Partner", [0, 1],
        format_func=lambda x: f"{x} ({'Yes' if x == 1 else 'No'})")
    dependents = st.sidebar.selectbox(
        "Dependents", [0, 1],
        format_func=lambda x: f"{x} ({'Yes' if x == 1 else 'No'})")

    st.sidebar.markdown("---")

    # Account
    st.sidebar.subheader("💼 Account Information")
    tenure = st.sidebar.number_input(
        "Tenure (months)", min_value=0, max_value=100, value=12, step=1)
    contract = st.sidebar.selectbox(
        "Contract", ['Month-to-month', 'One year', 'Two year'])
    paperless_billing = st.sidebar.selectbox(
        "Paperless Billing", [0, 1],
        format_func=lambda x: f"{x} ({'Yes' if x == 1 else 'No'})")
    payment_method = st.sidebar.selectbox(
        "Payment Method",
        ['Electronic check', 'Mailed check',
         'Bank transfer (automatic)', 'Credit card (automatic)'])

    st.sidebar.markdown("---")

    # Charges
    st.sidebar.subheader("💰 Charges")
    monthly_charges = st.sidebar.number_input(
        "Monthly Charges ($)", min_value=0.0, max_value=500.0,
        value=50.0, step=0.05, format="%.2f")
    total_charges = st.sidebar.number_input(
        "Total Charges ($)", min_value=0.0, max_value=10000.0,
        value=round(float(monthly_charges * tenure), 2),
        step=0.05, format="%.2f")

    st.sidebar.markdown("---")

    # Services
    st.sidebar.subheader("📡 Services")
    phone_service = st.sidebar.selectbox(
        "Phone Service", [1, 0],
        format_func=lambda x: f"{x} ({'Yes' if x == 1 else 'No'})")
    multiple_lines = st.sidebar.selectbox(
        "Multiple Lines", ['No', 'Yes', 'No phone service'])
    internet_service = st.sidebar.selectbox(
        "Internet Service", ['Fiber optic', 'DSL', 'No'])

    st.sidebar.markdown("---")

    # Add-on Services
    st.sidebar.subheader("🔒 Internet Add-on Services")
    online_security = st.sidebar.selectbox(
        "Online Security", ['No', 'Yes', 'No internet service'])
    online_backup = st.sidebar.selectbox(
        "Online Backup", ['No', 'Yes', 'No internet service'])
    device_protection = st.sidebar.selectbox(
        "Device Protection", ['No', 'Yes', 'No internet service'])
    tech_support = st.sidebar.selectbox(
        "Tech Support", ['No', 'Yes', 'No internet service'])
    streaming_tv = st.sidebar.selectbox(
        "Streaming TV", ['No', 'Yes', 'No internet service'])
    streaming_movies = st.sidebar.selectbox(
        "Streaming Movies", ['No', 'Yes', 'No internet service'])

    # Collect inputs
    user_input = {
        'customerID': customer_id,
        'tenure': tenure,
        'PhoneService': phone_service,
        'PaperlessBilling': paperless_billing,
        'MonthlyCharges': monthly_charges,
        'TotalCharges': total_charges,
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'Contract': contract,
        'PaymentMethod': payment_method,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies
    }

    # =============================================
    # CUSTOMER SUMMARY — ALL 19 VARIABLES
    # =============================================
    st.markdown("## 👤 Customer Summary")

    # --- Row 1: ID & Demographics ---
    st.markdown("#### 🆔 Identification & Demographics")
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Customer ID", customer_id)
    with col2:
        st.metric("Gender", gender)
    with col3:
        st.metric("Senior Citizen", "Yes" if senior_citizen == 1 else "No")
    with col4:
        st.metric("Partner", "Yes" if partner == 1 else "No")
    with col5:
        st.metric("Dependents", "Yes" if dependents == 1 else "No")

    # --- Row 2: Account Information ---
    st.markdown("#### 💼 Account Information")
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Tenure", f"{tenure} months")
    with col2:
        st.metric("Contract", contract)
    with col3:
        st.metric("Paperless Billing", "Yes" if paperless_billing == 1 else "No")
    with col4:
        st.metric("Payment Method", payment_method)

    # --- Row 3: Charges ---
    st.markdown("#### 💰 Charges")
    col1, col2 = st.columns(2)
    with col1:
        st.metric("Monthly Charges", f"${monthly_charges:.2f}")
    with col2:
        st.metric("Total Charges", f"${total_charges:.2f}")

    # --- Row 4: Phone & Internet Services ---
    st.markdown("#### 📡 Phone & Internet Services")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Phone Service", "Yes" if phone_service == 1 else "No")
    with col2:
        st.metric("Multiple Lines", multiple_lines)
    with col3:
        st.metric("Internet Service", internet_service)

    # --- Row 5: Internet Add-on Services ---
    st.markdown("#### 🔒 Internet Add-on Services")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Online Security", online_security)
    with col2:
        st.metric("Online Backup", online_backup)
    with col3:
        st.metric("Device Protection", device_protection)

    col4, col5, col6 = st.columns(3)
    with col4:
        st.metric("Tech Support", tech_support)
    with col5:
        st.metric("Streaming TV", streaming_tv)
    with col6:
        st.metric("Streaming Movies", streaming_movies)

    # --- Full Summary Table (Expandable) ---
    with st.expander("📋 View All Inputs as Table"):
        summary_data = {
            'Field': [
                'Customer ID', 'Gender', 'Senior Citizen', 'Partner',
                'Dependents', 'Tenure (months)', 'Contract',
                'Paperless Billing', 'Payment Method',
                'Monthly Charges ($)', 'Total Charges ($)',
                'Phone Service', 'Multiple Lines', 'Internet Service',
                'Online Security', 'Online Backup', 'Device Protection',
                'Tech Support', 'Streaming TV', 'Streaming Movies'
            ],
            'Value': [
                customer_id, gender,
                'Yes' if senior_citizen == 1 else 'No',
                'Yes' if partner == 1 else 'No',
                'Yes' if dependents == 1 else 'No',
                tenure, contract,
                'Yes' if paperless_billing == 1 else 'No',
                payment_method,
                f"${monthly_charges:.2f}", f"${total_charges:.2f}",
                'Yes' if phone_service == 1 else 'No',
                multiple_lines, internet_service,
                online_security, online_backup, device_protection,
                tech_support, streaming_tv, streaming_movies
            ],
            'Category': [
                'Identification', 'Demographics', 'Demographics',
                'Demographics', 'Demographics',
                'Account', 'Account', 'Account', 'Account',
                'Charges', 'Charges',
                'Services', 'Services', 'Services',
                'Add-on Services', 'Add-on Services', 'Add-on Services',
                'Add-on Services', 'Add-on Services', 'Add-on Services'
            ]
        }
        summary_df = pd.DataFrame(summary_data)
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # =============================================
    # PREDICT
    # =============================================
    if st.button("🔮 Predict Churn", type="primary", use_container_width=True):

        features_df = preprocess_input(user_input)

        with st.expander("🔍 View Preprocessed Feature Vector (30 features)"):
            st.dataframe(features_df, use_container_width=True)
            st.markdown(f"**Shape:** {features_df.shape}")

        results_df = get_all_predictions(
            features_df, sklearn_models, onnx_models, scalers)

        # --- Individual Results ---
        st.markdown("## 📊 Prediction Results")
        st.markdown("---")

        for _, row in results_df.iterrows():
            col1, col2, col3, col4 = st.columns([2.5, 1.5, 1.5, 1.5])
            with col1:
                st.markdown(f"**🤖 {row['Model']}**")
            with col2:
                if row['Prediction'] == 1:
                    st.markdown("🔴 **Churn**")
                elif row['Prediction'] == 0:
                    st.markdown("🟢 **No Churn**")
                else:
                    st.markdown("⚠️ **Error**")
            with col3:
                st.markdown(f"Churn Prob: **{row['Prob_Churn']}%**")
            with col4:
                st.markdown(f"Confidence: **{row['Confidence']}%**")

        st.markdown("---")

        # --- Results Table ---
        st.markdown("### 📋 Detailed Results Table")
        display_df = results_df[['Model', 'Prediction_Label',
                                  'Prob_No_Churn', 'Prob_Churn',
                                  'Confidence']].copy()
        display_df.columns = ['Model', 'Prediction', 'P(No Churn) %',
                               'P(Churn) %', 'Confidence %']
        st.dataframe(display_df, use_container_width=True, hide_index=True)

        st.markdown("---")

        # --- Voting Summary ---
        st.markdown("## 🗳️ Model Voting Summary")

        valid = results_df[results_df['Prediction'] >= 0]

        if len(valid) > 0:
            churn_n = int((valid['Prediction'] == 1).sum())
            no_churn_n = int((valid['Prediction'] == 0).sum())
            total_n = len(valid)
            avg_prob = round(valid['Prob_Churn'].mean(), 2)

            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("🔴 Predicting Churn", f"{churn_n} / {total_n}")
            with col2:
                st.metric("🟢 Predicting No Churn", f"{no_churn_n} / {total_n}")
            with col3:
                st.metric("📊 Avg Churn Prob", f"{avg_prob}%")
            with col4:
                majority = "Churn" if churn_n > no_churn_n else "No Churn"
                if churn_n == no_churn_n:
                    majority = "Tie"
                st.metric("🏆 Majority Vote", majority)

            st.markdown("---")

            # Voting Count Table
            st.markdown("### 📊 Voting Count")
            vote_df = pd.DataFrame({
                'Prediction': ['No Churn (0)', 'Churn (1)'],
                'Models': [no_churn_n, churn_n],
                'Percentage': [
                    f"{round(no_churn_n/total_n*100, 1)}%",
                    f"{round(churn_n/total_n*100, 1)}%"]
            })
            st.dataframe(vote_df, use_container_width=True, hide_index=True)

            # Models breakdown
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### 🟢 Predicting No Churn")
                for m in valid[valid['Prediction'] == 0]['Model']:
                    p = valid[valid['Model'] == m]['Prob_Churn'].values[0]
                    st.markdown(f"- ✅ **{m}** ({p}%)")
                if no_churn_n == 0:
                    st.markdown("_None_")
            with col2:
                st.markdown("#### 🔴 Predicting Churn")
                for m in valid[valid['Prediction'] == 1]['Model']:
                    p = valid[valid['Model'] == m]['Prob_Churn'].values[0]
                    st.markdown(f"- ⚠️ **{m}** ({p}%)")
                if churn_n == 0:
                    st.markdown("_None_")

            st.markdown("---")

            # Bar Chart
            st.markdown("### 📈 Churn Probability by Model")
            chart = valid[['Model', 'Prob_Churn']].sort_values(
                'Prob_Churn', ascending=True).set_index('Model')
            chart.columns = ['Churn Probability (%)']
            st.bar_chart(chart, use_container_width=True)

            st.markdown("---")

            # Final Recommendation
            st.markdown("## 🎯 Final Recommendation")

            if avg_prob >= 70:
                st.error(f"""
                    ⚠️ **HIGH CHURN RISK**

                    - **Customer ID:** {customer_id}
                    - **Average Churn Probability:** {avg_prob}%
                    - **Models Predicting Churn:** {churn_n} / {total_n}
                    - **Majority Vote:** {majority}

                    **Recommended Action:** 🚨 Immediate retention intervention!
                """)
            elif avg_prob >= 40:
                st.warning(f"""
                    ⚡ **MODERATE CHURN RISK**

                    - **Customer ID:** {customer_id}
                    - **Average Churn Probability:** {avg_prob}%
                    - **Models Predicting Churn:** {churn_n} / {total_n}
                    - **Majority Vote:** {majority}

                    **Recommended Action:** 👀 Monitor and engage proactively.
                """)
            else:
                st.success(f"""
                    ✅ **LOW CHURN RISK**

                    - **Customer ID:** {customer_id}
                    - **Average Churn Probability:** {avg_prob}%
                    - **Models Predicting No Churn:** {no_churn_n} / {total_n}
                    - **Majority Vote:** {majority}

                    **Recommended Action:** 😊 Continue regular engagement.
                """)

        else:
            st.error("No valid predictions. Please check model files.")

    # Footer
    st.markdown("---")
    st.markdown(
        f"<div style='text-align: center; color: gray; font-size: 14px;'>"
        f"📱 Telecom Churn Predictor | "
        f"ONNX: {len(onnx_models)} | Sklearn: {len(sklearn_models)} | "
        f"Scalers: {len(scalers)}</div>",
        unsafe_allow_html=True)


if __name__ == '__main__':
    main()