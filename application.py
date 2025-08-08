from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model and scaler
model = pickle.load(open('regression.pkl', 'rb'))
scaler = pickle.load(open('scalar.pkl', 'rb'))

# Encoding maps for categorical
sex_map = {'male': 0, 'female': 1}
embarked_map = {'C': 0, 'Q': 1, 'S': 2}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # Extract and preprocess input
        pclass = int(data['pclass'])
        sex = sex_map[data['sex']]
        age = float(data['age'])
        sibsp = int(data['sibsp'])
        parch = int(data['parch'])
        fare = float(data['fare'])
        embarked = embarked_map[data['embarked']]
        
        # Arrange features in correct order your model expects
        features = np.array([[pclass, sex, age, sibsp, parch, fare, embarked]])
        
        # Scale features
        features_scaled = scaler.transform(features)
        
        # Predict survival probability (assuming regression outputs prob)
        pred_prob = model.predict(features_scaled)[0]
        pred_class = 1 if pred_prob >= 0.5 else 0
        
        return jsonify({
            'prediction': pred_class,
            'probability': round(float(pred_prob), 3)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 400


if __name__ == '__main__':
    app.run(debug=True)
