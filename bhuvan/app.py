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
        csv_data = data.get("csv_data")
        try:
            ratio = float(data.get("ratio", 0.7))
        except Exception as e:
            return jsonify({"error": "Invalid ratio: " + str(e)}), 400
        
        if not csv_data:
            return jsonify({"error": "Missing csv_data in the payload."}), 400

        try:
            # Parse CSV: each row separated by newline, each value separated by comma.
            rows = csv_data.strip().splitlines()
            data_list = [list(map(float, row.split(','))) for row in rows if row.strip() != '']
            data_array = np.array(data_list)
        except Exception as e:
            return jsonify({"error": "Error parsing csv_data: " + str(e)}), 400

        # Determine split index
        n_total = len(data_array)
        n_train = int(ratio * n_total)
        if n_train < 1 or n_train >= n_total:
            return jsonify({"error": "Invalid ratio resulting in empty train or test set."}), 400
        
        try:
            X_train = data_array[:n_train, :-1]
            y_train = data_array[:n_train, -1]
            X_test = data_array[n_train:, :-1]
        except Exception as e:
            return jsonify({"error": "Error processing data arrays: " + str(e)}), 400
        
        try:
            model = LinearRegression()
            model.fit(X_train, y_train)
            predictions = model.predict(X_test).tolist()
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
