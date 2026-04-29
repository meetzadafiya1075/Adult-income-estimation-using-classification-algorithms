
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier

# Load the dataset
df = pd.read_csv("adult_innovative.csv")

# Replace '?' with NaN and then fill NaN with mode for categorical columns
for col in ['workclass', 'occupation', 'native-country']:
    df[col] = df[col].replace('?', pd.NA)
    df[col] = df[col].fillna(df[col].mode()[0])

# Define target and features
X = df.drop('income', axis=1)
y = df['income']

# Encode target variable
le = LabelEncoder()
y = le.fit_transform(y)

# Identify categorical and numerical features
categorical_features = X.select_dtypes(include=['object']).columns
numerical_features = X.select_dtypes(include=['int64']).columns

# Create a column transformer for preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ('num', 'passthrough', numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ])

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Dictionary to store models and their filenames
models = {}

# --- Model Training --- 

# 1. Logistic Regression
log_reg_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42, max_iter=1000))
])
log_reg_model.fit(X_train, y_train)
models['Logistic Regression'] = {'model': log_reg_model, 'filename': 'logistic_regression_model.pkl'}
print(f'Logistic Regression accuracy: {log_reg_model.score(X_test, y_test):.2f}')

# Save all trained models and label encoder
for model_name, model_data in models.items():
    joblib.dump(model_data['model'], model_data['filename'])

joblib.dump(le, 'label_encoder.pkl')

print('All models and label encoder saved successfully.')

