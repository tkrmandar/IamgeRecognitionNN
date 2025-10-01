from flask import Flask, request, jsonify
from flask_cors import CORS   # 👈 add this
import tensorflow as tf
import numpy as np
import cv2
cifar10 = tf.keras.datasets.cifar10

# Load labels
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
               'dog', 'frog', 'horse', 'ship', 'truck']

# Load model
MODEL_PATH = "best_model.h5"
model = tf.keras.models.load_model(MODEL_PATH)

# Init Flask
app = Flask(__name__)
CORS(app)

def preprocess_image(image_bytes):
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    img = cv2.resize(img, (32, 32))
    img = img.astype("float32") / 255.0
    img = np.expand_dims(img, axis=0)
    return img

@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    
    file = request.files["file"]
    img = preprocess_image(file.read())
    preds = model.predict(img)[0]
    label = class_names[np.argmax(preds)]
    
    return jsonify({
        "label": label,
        "probabilities": preds.tolist()
    })

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
