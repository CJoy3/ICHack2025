import os
from flask import Flask, request, jsonify, send_from_directory
import openai
from sklearn.linear_model import LinearRegression
import numpy as np

app = Flask(__name__, static_folder='static')

# Set your OpenAI API key here or via an environment variable named OPENAI_API_KEY
openai.api_key = os.getenv("OPENAI_API_KEY", "your-api-key-here")

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/run-model', methods=['POST'])
def run_model():
    data = request.get_json()
    model_type = data.get("model_type", "")
    model_name = data.get("model_name", "Unnamed Model")
    
    # Call OpenAI to generate a code snippet (for demonstration)
    prompt = (f"Generate Python code to create and train a {model_type} model using scikit-learn "
              f"with a model name '{model_name}'. The training data is provided in CSV format, "
              "with each row containing feature values and a target value in the last column. "
              "Include splitting of data based on a train:test ratio.")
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
    
    if model_type == "linearRegression":
        train_csv = data.get("train_csv_data")
        predict_csv = data.get("predict_csv_data")
        try:
            ratio = float(data.get("ratio", 0.7))
        except Exception as e:
            return jsonify({"error": "Invalid ratio: " + str(e)}), 400
        
        if not train_csv:
            return jsonify({"error": "Missing train_csv_data in the payload."}), 400
        if not predict_csv:
            return jsonify({"error": "Missing predict_csv_data in the payload."}), 400

        try:
            # Parse training CSV data
            train_rows = train_csv.strip().splitlines()
            train_list = [list(map(float, row.split(','))) for row in train_rows if row.strip() != '']
            train_array = np.array(train_list)
        except Exception as e:
            return jsonify({"error": "Error parsing train_csv_data: " + str(e)}), 400

        try:
            # Parse prediction CSV data
            predict_rows = predict_csv.strip().splitlines()
            predict_list = [list(map(float, row.split(','))) for row in predict_rows if row.strip() != '']
            X_predict = np.array(predict_list)
        except Exception as e:
            return jsonify({"error": "Error parsing predict_csv_data: " + str(e)}), 400

        try:
            # Assume training data rows contain features and target (last column)
            X_train = train_array[:, :-1]
            y_train = train_array[:, -1]
        except Exception as e:
            return jsonify({"error": "Error processing train data: " + str(e)}), 400

        try:
            model = LinearRegression()
            model.fit(X_train, y_train)
            predictions = model.predict(X_predict).tolist()
        except Exception as e:
            return jsonify({"error": "Error training model or making predictions: " + str(e)}), 500
        
        return jsonify({
            "generated_code": generated_code,
            "predictions": predictions
        })
    else:
        return jsonify({"error": "Model type not supported."}), 400

if __name__ == '__main__':
    app.run(debug=True)
