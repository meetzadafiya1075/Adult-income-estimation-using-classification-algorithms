
import streamlit as st
import pandas as pd
import joblib

# Load the label encoder
label_encoder = joblib.load("label_encoder.pkl")

# Load all trained models
models = {
    "Logistic Regression": joblib.load("logistic_regression_model.pkl"),
    "Decision Tree": joblib.load("decision_tree_model.pkl"),
    "Pruned Decision Tree": joblib.load("pruned_decision_tree_model.pkl"),
    "Random Forest": joblib.load("random_forest_model.pkl"),
    "Tuned Random Forest": joblib.load("tuned_random_forest_model.pkl"),
    "Bagging": joblib.load("bagging_model.pkl"),
    "Boosting": joblib.load("boosting_model.pkl"),
    "KNN": joblib.load("knn_model.pkl"),
}

# Set page configuration
st.set_page_config(
    page_title="Adult Income Estimation",
    page_icon="💰",
    layout="wide"
)

# Title and description
st.title("💰 Adult Income Estimation")
st.markdown("""
This application predicts whether an individual's income exceeds $50K per year based on census data.
Enter the details below to get a prediction.
""")

# Model selection
selected_model_name = st.sidebar.selectbox(
    "Select Model",
    list(models.keys())
)
model = models[selected_model_name]

st.sidebar.subheader("Model Information")
st.sidebar.write(f"**Selected Model:** {selected_model_name}")

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("Personal Information")
    age = st.number_input("Age", min_value=17, max_value=90, value=30)
    education = st.selectbox("Education", [
        'Bachelors', 'HS-grad', '11th', 'Masters', '9th', 'Some-college',
        'Assoc-acdm', 'Assoc-voc', '7th-8th', 'Doctorate', 'Prof-school',
        '5th-6th', '10th', '1st-4th', 'Preschool', '12th'
    ])
    educational_num = st.number_input("Educational Number", min_value=1, max_value=16, value=10)
    marital_status = st.selectbox("Marital Status", [
        'Never-married', 'Married-civ-spouse', 'Divorced', 'Married-spouse-absent',
        'Separated', 'Married-AF-spouse', 'Widowed'
    ])
    relationship = st.selectbox("Relationship", [
        'Not-in-family', 'Husband', 'Wife', 'Own-child', 'Unmarried', 'Other-relative'
    ])
    race = st.selectbox("Race", [
        'White', 'Black', 'Asian-Pac-Islander', 'Amer-Indian-Eskimo', 'Other'
    ])
    gender = st.selectbox("Gender", ['Male', 'Female'])

with col2:
    st.subheader("Work Information")
    workclass = st.selectbox("Work Class", [
        'Private', 'Self-emp-not-inc', 'Self-emp-inc', 'Federal-gov',
        'Local-gov', 'State-gov', 'Without-pay', 'Never-worked'
    ])
    occupation = st.selectbox("Occupation", [
        'Tech-support', 'Craft-repair', 'Other-service', 'Sales', 'Exec-managerial',
        'Prof-specialty', 'Handlers-cleaners', 'Machine-op-inspct', 'Adm-clerical',
        'Farming-fishing', 'Transport-moving', 'Priv-house-serv', 'Protective-serv',
        'Armed-Forces'
    ])
    hours_per_week = st.number_input("Hours per Week", min_value=1, max_value=100, value=40)
    
    st.subheader("Financial Information")
    fnlwgt = st.number_input("Final Weight", min_value=0, value=200000)
    capital_gain = st.number_input("Capital Gain", min_value=0, value=0)
    capital_loss = st.number_input("Capital Loss", min_value=0, value=0)
    
    st.subheader("Location")
    native_country = st.selectbox("Native Country", [
        'United-States', 'Cambodia', 'England', 'Puerto-Rico', 'Canada', 'Germany',
        'Outlying-US(Guam-USVI-etc)', 'India', 'Japan', 'Greece', 'South', 'China',
        'Cuba', 'Iran', 'Honduras', 'Philippines', 'Italy', 'Poland', 'Jamaica',
        'Vietnam', 'Mexico', 'Portugal', 'Ireland', 'France', 'Dominican-Republic',
        'Laos', 'Ecuador', 'Taiwan', 'Haiti', 'Columbia', 'Hungary', 'Guatemala',
        'Nicaragua', 'Scotland', 'Thailand', 'Yugoslavia', 'El-Salvador',
        'Trinadad&Tobago', 'Peru', 'Hong', 'Holand-Netherlands'
    ])

# Create a predict button
if st.button("Predict Income", type="primary"):
    # Create a dataframe with the input data
    input_data = pd.DataFrame({
        'age': [age],
        'workclass': [workclass],
        'fnlwgt': [fnlwgt],
        'education': [education],
        'educational-num': [educational_num],
        'marital-status': [marital_status],
        'occupation': [occupation],
        'relationship': [relationship],
        'race': [race],
        'gender': [gender],
        'capital-gain': [capital_gain],
        'capital-loss': [capital_loss],
        'hours-per-week': [hours_per_week],
        'native-country': [native_country]
    })
    
    # Make prediction
    prediction = model.predict(input_data)
    
    # Check if the model has predict_proba (some models like GridSearchCV might not directly)
    if hasattr(model, 'predict_proba'):
        prediction_proba = model.predict_proba(input_data)
        # Decode the prediction
        predicted_income = label_encoder.inverse_transform(prediction)[0]
        
        # Display the result
        st.markdown("---")
        st.subheader("Prediction Result")
        
        if predicted_income == ">50K":
            st.success(f"**Predicted Income: {predicted_income}**")
            st.balloons()
        else:
            st.info(f"**Predicted Income: {predicted_income}**")
        
        # Display prediction probabilities
        st.markdown("### Prediction Confidence")
        col_prob1, col_prob2 = st.columns(2)
        
        with col_prob1:
            st.metric("Probability of <=50K", f"{prediction_proba[0][0]:.2%}")
        
        with col_prob2:
            st.metric("Probability of >50K", f"{prediction_proba[0][1]:.2%}")
    else:
        # For models without predict_proba, just show the prediction
        predicted_income = label_encoder.inverse_transform(prediction)[0]
        st.markdown("---")
        st.subheader("Prediction Result")
        if predicted_income == ">50K":
            st.success(f"**Predicted Income: {predicted_income}**")
            st.balloons()
        else:
            st.info(f"**Predicted Income: {predicted_income}**")

# Add footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>Built with Streamlit | Multiple Models</p>
</div>
""", unsafe_allow_html=True)

