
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

# Replace \'?\' with NaN and then fill NaN with mode for categorical columns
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

# Save label encoder
joblib.dump(le, 'label_encoder.pkl')

# --- Model Training --- 

# 1. Logistic Regression
log_reg_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', LogisticRegression(solver='liblinear', random_state=42, max_iter=1000))
])
log_reg_model.fit(X_train, y_train)
joblib.dump(log_reg_model, 'logistic_regression_model.pkl')
print(f'Logistic Regression accuracy: {log_reg_model.score(X_test, y_test):.2f}')

# 2. Decision Tree
decision_tree_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(random_state=42))
])
decision_tree_model.fit(X_train, y_train)
joblib.dump(decision_tree_model, 'decision_tree_model.pkl')
print(f'Decision Tree accuracy: {decision_tree_model.score(X_test, y_test):.2f}')

# 3. Pruned Decision Tree (simple pruning by max_depth)
pruned_dt_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', DecisionTreeClassifier(max_depth=5, random_state=42))
])
pruned_dt_model.fit(X_train, y_train)
joblib.dump(pruned_dt_model, 'pruned_decision_tree_model.pkl')
print(f'Pruned Decision Tree accuracy: {pruned_dt_model.score(X_test, y_test):.2f}')

# 4. Random Forest
random_forest_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
])
random_forest_model.fit(X_train, y_train)
joblib.dump(random_forest_model, 'random_forest_model.pkl')
print(f'Random Forest accuracy: {random_forest_model.score(X_test, y_test):.2f}')

# 5. Tuned Random Forest (using GridSearchCV for a small set of parameters)
param_grid_rf = {
    'classifier__n_estimators': [50],
    'classifier__max_depth': [5]
}
grid_search_rf = GridSearchCV(Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(random_state=42))
]), param_grid_rf, cv=3, n_jobs=-1, verbose=0)
grid_search_rf.fit(X_train, y_train)
joblib.dump(grid_search_rf, 'tuned_random_forest_model.pkl')
print(f'Tuned Random Forest accuracy: {grid_search_rf.score(X_test, y_test):.2f}')

# 6. Bagging Classifier
bagging_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', BaggingClassifier(estimator=DecisionTreeClassifier(random_state=42), random_state=42))
])
bagging_model.fit(X_train, y_train)
joblib.dump(bagging_model, 'bagging_model.pkl')
print(f'Bagging accuracy: {bagging_model.score(X_test, y_test):.2f}')

# 7. Gradient Boosting Classifier
boosting_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', GradientBoostingClassifier(random_state=42))
])
boosting_model.fit(X_train, y_train)
joblib.dump(boosting_model, 'boosting_model.pkl')
print(f'Boosting accuracy: {boosting_model.score(X_test, y_test):.2f}')

# 8. K-Nearest Neighbors
knn_model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', KNeighborsClassifier())
])
knn_model.fit(X_train, y_train)
joblib.dump(knn_model, 'knn_model.pkl')
print(f'KNN accuracy: {knn_model.score(X_test, y_test):.2f}')

print('All models and label encoder saved successfully.')

