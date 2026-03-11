from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

# --- Configuration ---
MODEL_PATH = 'traffic_sign_classifier.h5'
IMAGE_SIZE = (30, 30)

SIGN_NAMES = [
    "Speed limit (20km/h)", "Speed limit (30km/h)", "Speed limit (50km/h)", 
    "Speed limit (60km/h)", "Speed limit (70km/h)", "Speed limit (80km/h)", 
    "End of speed limit (80km/h)", "Speed limit (100km/h)", "Speed limit (120km/h)", 
    "No passing", "No passing for vehicles over 3.5 metric tons", "Right-of-way at the next intersection", 
    "Priority road", "Yield", "Stop", "No vehicles", "Vehicles over 3.5 metric tons prohibited", 
    "No entry", "General caution", "Dangerous curve to the left", "Dangerous curve to the right",
    "Bumpy road", "Slippery road", "Road narrows on the right", "Road work", 
    "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing", 
    "Icy/Snow", "Wild animals crossing", "End of all speed and passing limits", "Turn right ahead", 
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", 
    "Keep right", "Keep left", "Roundabout mandatory", "End of no passing", 
    "End of no passing for vehicles over 3.5 metric tons"
]

app = Flask(__name__)
model = None

# --- Custom fixes for TF version mismatch ---
class FixedInputLayer(tf.keras.layers.InputLayer):
    def __init__(self, **kwargs):
        if 'batch_shape' in kwargs:
            kwargs.pop('batch_shape')
        super().__init__(**kwargs)

class DTypePolicy:
    def __init__(self, name=None, **kwargs):
        pass
    def get_config(self):
        return {'name': 'float32'}
    @classmethod
    def from_config(cls, config):
        return cls(**config)

# --- Load model safely ---
def load_model_safely():
    global model
    if not os.path.isfile(MODEL_PATH):
        print(f"Model file not found: {MODEL_PATH}")
        return False
    
    try:
        custom_objects = {'InputLayer': FixedInputLayer, 'DTypePolicy': DTypePolicy}
        model = tf.keras.models.load_model(MODEL_PATH, custom_objects=custom_objects, compile=False)
        print("Model loaded successfully.")
        return True
    except Exception as e:
        print(f"Failed to load model: {e}")
        return False

# --- Routes ---
@app.route('/')
def index():
    return render_template('server_side_index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if model is None:
        return jsonify({"error": "Model not loaded. Check server logs."}), 503

    if 'image' not in request.files:
        return jsonify({"error": "No image file provided."}), 400

    try:
        file = request.files['image']
        image = Image.open(io.BytesIO(file.read()))
        image = image.resize(IMAGE_SIZE)
        image_array = np.array(image) / 255.0
        input_tensor = np.expand_dims(image_array, axis=0)

        prediction = model.predict(input_tensor)
        predicted_index = int(np.argmax(prediction[0]))
        confidence = float(np.max(prediction[0]))

        return jsonify({
            "predicted_class_id": predicted_index,
            "predicted_sign": SIGN_NAMES[predicted_index],
            "confidence": confidence
        })

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500

# --- Main ---
if __name__ == '__main__':
    loaded = load_model_safely()
    if not loaded:
        print("WARNING: Server will start, but predictions will not work until the model is fixed.")
    print("Flask server running at http://127.0.0.1:5000/")
    app.run(debug=True)
