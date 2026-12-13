import os
import sys
import pickle
import torch
import numpy as np
import librosa
import soundfile as sf
import tempfile
from flask import Flask, render_template, request, jsonify

# Resolution for root directories to import config and scripts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

import config
from src.model import DualBranchAttentionModel
from src.preprocess import load_and_standardize_audio, extract_features

app = Flask(__name__, template_folder='../frontend/templates')

# Global variables for model assets
model = None
scaler = None

def load_assets():
    global model, scaler
    scaler_path = os.path.join(config.CHECKPOINT_DIR, "scaler.pkl")
    model_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
    
    if not os.path.exists(scaler_path) or not os.path.exists(model_path):
        print("[Flask] Error: Scaler or Model checkpoints missing!")
        return False
        
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
        
    model = DualBranchAttentionModel(
        num_classes=len(config.CLASSES),
        handcrafted_dim=260,
        latent_dim=256,
        use_attention=config.USE_ATTENTION
    )
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    print("[Flask] Loaded model and scaler successfully.")
    return True

# Load model assets on startup
load_assets()

@app.route('/')
def index():
    # Render the main standard frontend HTML dashboard
    return render_template('index.html')

@app.route('/health')
def health():
    return jsonify({
        "status": "healthy",
        "model_loaded": (model is not None and scaler is not None)
    })

@app.route('/predict', methods=['POST'])
def predict():
    if model is None or scaler is None:
        return jsonify({"error": "Model checkpoints are not loaded on server."}), 500
        
    if 'audio' not in request.files:
        return jsonify({"error": "No audio file provided in request."}), 400
        
    audio_file = request.files['audio']
    mode = request.form.get('mode', 'spot')
    
    try:
        # Save uploaded/recorded audio to a temporary file
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
            audio_file.save(tmp_file.name)
            tmp_path = tmp_file.name
            
        # Load the full raw audio signal
        # librosa.load will automatically resample any input rate (like Mac mic 48kHz) to target 22050Hz
        y_full, sr = librosa.load(tmp_path, sr=config.SAMPLE_RATE, mono=config.MONO)
        
        # Clean up temporary file
        os.unlink(tmp_path)
        
        # Downsample waveform for HTML5 canvas/Chart.js plotting to avoid massive JSON payloads
        decimate_factor = max(1, len(y_full) // 500)
        waveform_decimated = y_full[::decimate_factor].tolist()
        
        if mode == 'spot':
            # Standardize length to exactly 3.0 seconds
            target_length = int(config.SAMPLE_RATE * config.AUDIO_DURATION)
            if len(y_full) < target_length:
                y = np.pad(y_full, (0, target_length - len(y_full)), mode='constant')
            else:
                y = y_full[:target_length]
                
            if np.max(np.abs(y)) > 0:
                y = y / np.max(np.abs(y))
                
            # Extract features
            log_mel, handcrafted = extract_features(y)
            handcrafted_norm = scaler.transform(handcrafted.reshape(1, -1)).squeeze(0)
            
            # Prepare PyTorch Tensors
            log_mel_tensor = torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
            handcrafted_tensor = torch.tensor(handcrafted_norm, dtype=torch.float32).unsqueeze(0)
            
            # Inference
            with torch.no_grad():
                logits = model(log_mel_tensor, handcrafted_tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
                
            pred_idx = np.argmax(probs)
            predicted_class = config.CLASSES[pred_idx]
            confidence = float(probs[pred_idx])
            
            probs_dict = {config.CLASSES[i]: float(probs[i]) for i in range(len(config.CLASSES))}
            
            return jsonify({
                "status": "success",
                "mode": "spot",
                "predicted_class": predicted_class,
                "confidence": confidence,
                "probabilities": probs_dict,
                "waveform": waveform_decimated
            })
            
        else:
            # --- CONTINUOUS SURVEILLANCE SLIDING WINDOW MODE ---
            window_size = int(config.SAMPLE_RATE * 3.0)
            step_size = int(config.SAMPLE_RATE * 0.5)
            
            if len(y_full) < window_size:
                y_full = np.pad(y_full, (0, window_size - len(y_full)), mode='constant')
                
            timestamps = []
            predictions = []
            confidences = []
            probs_history = []
            
            num_windows = int((len(y_full) - window_size) / step_size) + 1
            from src.preprocess import get_class_from_filename
            for i in range(num_windows):
                start = i * step_size
                end = start + window_size
                y_win = y_full[start:end]
                
                if np.max(np.abs(y_win)) > 0:
                    y_win = y_win / np.max(np.abs(y_win))
                    
                log_mel, handcrafted = extract_features(y_win)
                handcrafted_norm = scaler.transform(handcrafted.reshape(1, -1)).squeeze(0)
                
                log_mel_tensor = torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                handcrafted_tensor = torch.tensor(handcrafted_norm, dtype=torch.float32).unsqueeze(0)
                
                with torch.no_grad():
                    logits = model(log_mel_tensor, handcrafted_tensor)
                    probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
                    
                pred_idx = np.argmax(probs)
                        
                timestamps.append(float(start / config.SAMPLE_RATE))
                predictions.append(config.CLASSES[pred_idx])
                confidences.append(float(probs[pred_idx]))
                probs_history.append([float(p) for p in probs])
                
            return jsonify({
                "status": "success",
                "mode": "surveillance",
                "timestamps": timestamps,
                "predictions": predictions,
                "confidences": confidences,
                "probs_history": probs_history,
                "classes": config.CLASSES,
                "waveform": waveform_decimated
            })
            
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    port = int(os.environ.get("PORT", 5001))
    app.run(host='0.0.0.0', port=port, debug=True)
