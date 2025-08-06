
import pickle
import pandas as pd 
import numpy as np
import requests
from flask import Flask, request, jsonify, render_template

app = Flask(__name__)

# Load model and column structure
columns=pickle.load(open(r'models\columns.pkl', 'rb'))
model = pickle.load(open(r'models\vehical_simple_model.pkl', 'rb'))


@app.route('/')
def home():
    return render_template('form.html')  # Optional form UI

@app.route('/predict', methods=['POST'])
def predict():
    try:
        if request.is_json:
            data = request.get_json()
        else:
            # From HTML form
            data = {
                'Make': request.form['Make'],
                'Model': request.form['Model'],
                'Year': int(request.form['Year']),
                'Engine Size': float(request.form['Engine Size']),
                'Mileage': int(request.form['Mileage']),
                'Fuel Type': request.form['Fuel Type'],
                'Transmission': request.form['Transmission']
            }

        # Convert to DataFrame
        input_df = pd.DataFrame([data])

        # One-hot encode and align
        input_encoded = pd.get_dummies(input_df).astype(int)
        input_encoded = input_encoded.reindex(columns=columns, fill_value=0)

        # Predict
        prediction = model.predict(input_encoded)[0]

        return jsonify({'predicted_price': round(prediction, 2)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
