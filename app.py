import os
import cv2
from flask import Flask, render_template, request, jsonify
from utils.predict import predict_from_array

app = Flask(__name__)

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({"error": "No selected file"}), 400

    # Save uploaded file
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    # Read image with OpenCV
    img = cv2.imread(filepath)
    if img is None:
        return jsonify({"error": "Failed to read image"}), 400

    # Predict
    predicted_class, confidence = predict_from_array(img)

    return jsonify({
        "prediction": predicted_class,
        "confidence": confidence
    })


if __name__ == "__main__":
    app.run(debug=True)
