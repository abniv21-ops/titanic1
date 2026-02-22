"""
Train a Scikit-learn classification model on the Titanic dataset.
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
import pickle

# Load Titanic dataset from seaborn's built-in datasets (via URL)
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
df = pd.read_csv(url)

print(f"Dataset shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# Select features for the model
features = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']
target = 'Survived'

# Prepare the data
df_model = df[features + [target]].copy()

# Handle missing values
df_model['Age'] = df_model['Age'].fillna(df_model['Age'].median())
df_model['Fare'] = df_model['Fare'].fillna(df_model['Fare'].median())
df_model['Embarked'] = df_model['Embarked'].fillna(df_model['Embarked'].mode()[0])

# Encode categorical variables
le_sex = LabelEncoder()
le_embarked = LabelEncoder()

df_model['Sex'] = le_sex.fit_transform(df_model['Sex'])
df_model['Embarked'] = le_embarked.fit_transform(df_model['Embarked'])

# Split features and target
X = df_model[features]
y = df_model[target]

# Split into train and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest Classifier
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
train_score = model.score(X_train, y_train)
test_score = model.score(X_test, y_test)

print(f"\nModel Performance:")
print(f"Training Accuracy: {train_score:.4f}")
print(f"Test Accuracy: {test_score:.4f}")

# Save the model and encoders
model_data = {
    'model': model,
    'le_sex': le_sex,
    'le_embarked': le_embarked,
    'feature_names': features,
    'age_median': df['Age'].median(),
    'fare_median': df['Fare'].median()
}

with open('model.pkl', 'wb') as f:
    pickle.dump(model_data, f)

print("\nModel saved to 'model.pkl'")
