"""
Flask web application for Titanic survival prediction.
"""
from flask import Flask, render_template, request
import pickle
import numpy as np
import os

app = Flask(__name__)

# Load the trained model
model_path = os.path.join(os.path.dirname(__file__), 'model.pkl')
with open(model_path, 'rb') as f:
    model_data = pickle.load(f)

model = model_data['model']
le_sex = model_data['le_sex']
le_embarked = model_data['le_embarked']
feature_names = model_data['feature_names']
age_median = model_data['age_median']
fare_median = model_data['fare_median']


@app.route('/')
def home():
    """Render the home page with the prediction form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Process form data and return prediction."""
    try:
        # Get form data
        pclass = int(request.form['pclass'])
        sex = request.form['sex']
        age = request.form['age']
        sibsp = int(request.form['sibsp'])
        parch = int(request.form['parch'])
        fare = request.form['fare']
        embarked = request.form['embarked']

        # Handle empty age/fare with median values
        age = float(age) if age else age_median
        fare = float(fare) if fare else fare_median

        # Encode categorical variables
        sex_encoded = le_sex.transform([sex])[0]
        embarked_encoded = le_embarked.transform([embarked])[0]

        # Create feature array
        features = np.array([[pclass, sex_encoded, age, sibsp, parch, fare, embarked_encoded]])

        # Make prediction
        prediction = model.predict(features)[0]
        probability = model.predict_proba(features)[0]

        # Prepare result
        result = {
            'survived': bool(prediction),
            'probability': probability[1] * 100,  # Probability of survival
            'input_data': {
                'Passenger Class': pclass,
                'Sex': sex.capitalize(),
                'Age': age,
                'Siblings/Spouses': sibsp,
                'Parents/Children': parch,
                'Fare': f"${fare:.2f}",
                'Embarked': {'C': 'Cherbourg', 'Q': 'Queenstown', 'S': 'Southampton'}[embarked]
            }
        }

        return render_template('result.html', result=result)

    except Exception as e:
        return render_template('index.html', error=str(e))


if __name__ == '__main__':
    app.run(debug=True, port=5000)
