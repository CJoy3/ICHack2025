import os
from flask import Flask, request, jsonify, send_from_directory
import openai
import numpy as np
from sklearn.linear_model import LinearRegression, SGDRegressor, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPRegressor, MLPClassifier
from io import StringIO
import pandas as pd

app = Flask(__name__, static_folder='static')

# Set your OpenAI API key here or via environment variable OPENAI_API_KEY
openai.api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/run-model', methods=['POST'])
def run_model():
    data = request.get_json()
    model_type = data.get("model_type", "")
    model_name = data.get("model_name", "Unnamed Model")
    try:
        ratio = float(data.get("ratio", 0.2))
    except Exception as e:
        return jsonify({"error": "Invalid ratio: " + str(e)}), 400

    hyperparams = data.get("hyperparams", {})
    print(f"Received hyperparameters for model '{model_name}': {hyperparams}")
    
    prompt = (f"Generate Python code to create and train a {model_type} model using scikit-learn "
              f"with model name '{model_name}'. The training data is provided in CSV format. "
              f"Include splitting of data based on a train:test ratio of {ratio}. "
              f"Use the following hyperparameters: {hyperparams}.")
    try:
        openai_response = openai.Completion.create(
            engine="text-davinci-003",
            prompt=prompt,
            max_tokens=150,
            temperature=0.5
        )
        generated_code = openai_response.choices[0].text.strip()
    except Exception as e:
        generated_code = f"Error calling OpenAI API: {str(e)}"
    
    train_csv = data.get("train_csv_data")
    predict_csv = data.get("predict_csv_data")
    if not train_csv:
        return jsonify({"error": "Missing train_csv_data in the payload."}), 400
    if not predict_csv:
        return jsonify({"error": "Missing predict_csv_data in the payload."}), 400

    try:
        df_train = pd.read_csv(StringIO(train_csv), header=None)
        df_predict = pd.read_csv(StringIO(predict_csv), header=None)
    except Exception as e:
        return jsonify({"error": "Error parsing CSV data: " + str(e)}), 400

    X_train = df_train.iloc[:, :-1].copy()
    y_train = df_train.iloc[:, -1].copy()
    encoders = {}
    for col in X_train.columns:
        if X_train[col].dtype == object:
            X_train[col] = X_train[col].str.lower()
            le = LabelEncoder()
            X_train[col] = le.fit_transform(X_train[col])
            encoders[col] = le
    X_predict = df_predict.copy()
    for col in X_predict.columns:
        if X_predict[col].dtype == object:
            X_predict[col] = X_predict[col].str.lower()
            if col in encoders:
                try:
                    X_predict[col] = encoders[col].transform(X_predict[col])
                except Exception as e:
                    return jsonify({"error": f"Error encoding prediction data in column {col}: " + str(e)}), 400
            else:
                le = LabelEncoder()
                X_predict[col] = le.fit_transform(X_predict[col])
                encoders[col] = le
    target_encoder = None
    if y_train.dtype == object:
        y_train = y_train.str.lower()
        target_encoder = LabelEncoder()
        y_train = target_encoder.fit_transform(y_train)

    predictions = None
    try:
        if model_type == "feedforwardNN":
            nn_arch = data.get("nn_architecture", [])
            if len(nn_arch) == 0:
                return jsonify({"error": "No neuron layers specified for the neural network."}), 400
            model = MLPRegressor(hidden_layer_sizes=tuple(nn_arch), max_iter=1000)
            model.fit(X_train, y_train)
            preds = model.predict(X_predict)
            if target_encoder is not None:
                preds = np.clip(np.rint(preds), 0, len(target_encoder.classes_)-1).astype(int)
                predictions = target_encoder.inverse_transform(preds).tolist()
            else:
                predictions = preds.tolist()
        elif model_type in ["linearRegression", "polynomialRegression", "sgdRegression"]:
            if X_train.shape[0] == 0:
                return jsonify({"error": "No training data provided."}), 400
            if model_type == "linearRegression":
                model = LinearRegression()
            elif model_type == "polynomialRegression":
                model = make_pipeline(PolynomialFeatures(degree=2), LinearRegression())
            elif model_type == "sgdRegression":
                model = SGDRegressor(max_iter=1000, tol=1e-3)
            model.fit(X_train, y_train)
            preds = model.predict(X_predict)
            if target_encoder is not None:
                preds = np.clip(np.rint(preds), 0, len(target_encoder.classes_)-1).astype(int)
                predictions = target_encoder.inverse_transform(preds).tolist()
            else:
                predictions = preds.tolist()
        elif model_type in ["logisticRegression", "randomForest"]:
            if X_train.shape[0] == 0:
                return jsonify({"error": "No training data provided."}), 400
            if model_type == "logisticRegression":
                model = LogisticRegression(max_iter=1000)
            elif model_type == "randomForest":
                model = RandomForestClassifier()
            model.fit(X_train, y_train)
            preds = model.predict(X_predict)
            if target_encoder is not None:
                predictions = target_encoder.inverse_transform(preds).tolist()
            else:
                predictions = preds.tolist()
        else:
            return jsonify({"error": "Model type not supported."}), 400
    except Exception as e:
        return jsonify({"error": "Error training model or making predictions: " + str(e)}), 500

    return jsonify({
        "generated_code": generated_code,
        "predictions": predictions
    })

if __name__ == '__main__':
    app.run(debug=True)