"""
Flask Backend Server for MNIST Neural Network Visualizer

This server provides an API endpoint for the neural network predictions.
The frontend (HTML/CSS/JS) sends drawn images here for classification.

Endpoints:
    GET  /           - Serves the main HTML page
    POST /predict    - Receives image data, returns predictions and activations
    GET  /weights    - Returns the network weights for visualization
"""

import os
import json
import base64
import numpy as np
from io import BytesIO
from PIL import Image
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import torch
import torch.nn.functional as F

from model import MNISTClassifier, load_model
from preprocessing import preprocess_canvas

# Initialize Flask app
app = Flask(__name__, static_folder='static', static_url_path='/static')
CORS(app)  # Enable cross-origin requests

# Global model variable (loaded once at startup)
model = None


def get_model():
    """
    Load the model if not already loaded.
    Uses lazy loading to avoid unnecessary memory usage.
    """
    global model
    if model is None:
        model_path = 'models/mnist_cnn.pth'
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run 'python train_model.py' first."
            )
        model = load_model(model_path)
    return model


@app.route('/')
def index():
    """Serve the main HTML page."""
    return send_from_directory('.', 'index.html')


@app.route('/static/<path:filename>')
def serve_static(filename):
    """Serve static files (CSS, JS)."""
    return send_from_directory('static', filename)


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict the digit from the drawn image.
    
    Expects JSON with 'image' field containing base64 encoded image data.
    
    Returns:
        JSON with:
        - prediction: the predicted digit (0-9)
        - probabilities: probability for each digit
        - activations: neuron activations for each layer (for visualization)
    """
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode base64 image
        image_data = data['image']
        
        # Remove data URL prefix if present
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        # Decode base64 to bytes
        image_bytes = base64.b64decode(image_data)
        
        # Open as PIL Image
        image = Image.open(BytesIO(image_bytes))
        
        # Convert to numpy array (RGBA)
        img_array = np.array(image)
        
        # Preprocess for the neural network
        tensor = preprocess_canvas(img_array)
        
        if tensor is None:
            return jsonify({'error': 'Failed to process image'}), 400
        
        # Get the model
        nn_model = get_model()
        
        # Run inference with activations
        with torch.no_grad():
            output, activations = nn_model.forward_with_activations(tensor)
            probabilities = F.softmax(output, dim=1)
        
        # Get prediction
        prediction = torch.argmax(probabilities, dim=1).item()
        
        # Convert activations to lists for JSON
        activations_json = {}
        for layer_name, activation in activations.items():
            # Normalize activations to 0-1 range for visualization
            act = activation.squeeze().numpy()
            if layer_name != 'output':
                # ReLU outputs are >= 0, normalize by max
                act_max = act.max() if act.max() > 0 else 1
                act_normalized = (act / act_max).tolist()
            else:
                # Output layer: use softmax probabilities
                act_normalized = probabilities.squeeze().numpy().tolist()
            activations_json[layer_name] = act_normalized
        
        return jsonify({
            'prediction': prediction,
            'probabilities': probabilities.squeeze().numpy().tolist(),
            'activations': activations_json
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/weights', methods=['GET'])
def get_weights():
    """
    Get the network weights for visualization.
    
    Returns a subset of weights to avoid sending too much data.
    We sample connections to show the weight patterns.
    """
    try:
        nn_model = get_model()
        weights = nn_model.get_weights()
        
        # For visualization, we'll sample weights
        # Full weights would be too much data (784*128 + 128*64 + 64*10)
        weights_json = {}
        
        for layer_name, weight_matrix in weights.items():
            w = weight_matrix.numpy()
            weights_json[layer_name] = {
                'shape': list(w.shape),
                'min': float(w.min()),
                'max': float(w.max()),
                # Sample some weights for visualization
                'sample': w[:min(20, w.shape[0]), :min(20, w.shape[1])].tolist()
            }
        
        return jsonify(weights_json)
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    print("=" * 60)
    print("MNIST Neural Network Visualizer - Web Server")
    print("=" * 60)
    print("\nStarting server...")
    print("Open http://localhost:5000 in your browser")
    print("\nPress Ctrl+C to stop the server")
    print("=" * 60)
    
    # Run the Flask development server
    app.run(host='0.0.0.0', port=5000, debug=True)
