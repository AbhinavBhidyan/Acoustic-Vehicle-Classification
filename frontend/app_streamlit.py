import os
import sys
import tempfile
import pickle
import torch
import numpy as np
import pandas as pd
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import streamlit as st

# Set Streamlit Page Config
st.set_page_config(
    page_title="MELAUDIS - Acoustic Vehicle Classifier",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Resolution for root directories to import config and scripts
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.join(os.path.dirname(BASE_DIR), 'backend')
sys.path.append(BACKEND_DIR)

import config
from src.model import DualBranchAttentionModel
from src.preprocess import load_and_standardize_audio, extract_features

# Custom Premium Styling (Dark Mode / Glassmorphism theme)
st.markdown("""
    <style>
    /* Dark aesthetic background */
    .stApp {
        background-color: #0e1117;
        color: #e2e8f0;
    }
    
    /* Header card design */
    .header-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 24px;
        margin-bottom: 24px;
        text-align: center;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.1), 0 2px 4px -1px rgba(0, 0, 0, 0.06);
    }
    .header-title {
        color: #38bdf8;
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
        font-size: 2.5rem;
        margin-bottom: 8px;
    }
    .header-subtitle {
        color: #94a3b8;
        font-size: 1.1rem;
        font-weight: 300;
    }
    
    /* Metric Card styling */
    .metric-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 16px;
        text-align: center;
        margin-bottom: 16px;
    }
    .metric-value {
        color: #10b981;
        font-size: 2rem;
        font-weight: 700;
    }
    .metric-label {
        color: #94a3b8;
        font-size: 0.9rem;
    }
    
    /* Prediction Banner */
    .pred-banner {
        background: linear-gradient(90deg, #0369a1 0%, #0284c7 100%);
        border-radius: 8px;
        padding: 16px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin-bottom: 20px;
        box-shadow: 0 10px 15px -3px rgba(3, 105, 161, 0.3);
    }
    </style>
    """, unsafe_allow_html=True)

# Helper function to load model and scaler
@st.cache_resource
def load_assets():
    scaler_path = os.path.join(config.CHECKPOINT_DIR, "scaler.pkl")
    model_path = os.path.join(config.CHECKPOINT_DIR, "best_model.pth")
    
    # Verify file paths exist
    if not os.path.exists(scaler_path):
        st.error(f"StandardScaler checkpoint not found at {scaler_path}. Please fit a model first.")
        return None, None
    if not os.path.exists(model_path):
        st.error(f"Trained model checkpoint weights not found at {model_path}. Please train a model first.")
        return None, None
        
    # Load StandardScaler
    with open(scaler_path, "rb") as f:
        scaler = pickle.load(f)
        
    # Load Dual-Branch Model
    model = DualBranchAttentionModel(
        num_classes=len(config.CLASSES),
        handcrafted_dim=260,
        latent_dim=256,
        use_attention=config.USE_ATTENTION
    )
    
    # Load weights
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    
    return model, scaler

# Load assets
model, scaler = load_assets()

# --- SIDEBAR CONTENT ---
with st.sidebar:
    st.image("https://img.icons8.com/nolan/96/artificial-intelligence.png", width=70)
    st.title("System Parameters")
    
    st.subheader("Model Specs")
    st.write(f"- **Device:** `{config.DEVICE}`")
    st.write(f"- **Attention Block:** `{'Enabled (SE)' if config.USE_ATTENTION else 'Disabled'}`")
    st.write(f"- **Minority Oversampling:** `{config.AUGMENT_FACTOR}x`")
    
    st.subheader("Acoustic Specs")
    st.write(f"- **Sampling Rate:** `{config.SAMPLE_RATE} Hz`")
    st.write(f"- **Duration:** `{config.AUDIO_DURATION}s` (Mono)")
    st.write(f"- **MFCC Count:** `{config.MFCC_COUNT}`")
    st.write(f"- **Mel Bands (N_MELS):** `{config.N_MELS}`")
    
    st.markdown("---")
    st.caption("Developed for the DRDO Acoustic Vehicle Detection and Classification Handover Project.")

# --- HEADER SECTION ---
st.markdown("""
    <div class="header-card">
        <div class="header-title">🎙️ MELAUDIS Classification Portal</div>
        <div class="header-subtitle">Acoustic vehicle signature recognition using a Dual-Branch ResCNN/MLP Feature Fusion Neural Network</div>
    </div>
    """, unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🎙️ Audio Inference Panel", "📈 Training Diagnostics", "🔍 Architecture Specs"])

# --- TAB 1: SINGLE AUDIO INFERENCE ---
with tab1:
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("1. Input Sound Signature")
        input_method = st.radio("Choose Input Source", ["📂 Upload WAV File", "🎙️ Record from Microphone"], horizontal=True)
        
        audio_source = None
        if input_method == "📂 Upload WAV File":
            audio_source = st.file_uploader("Select a vehicle passage WAV file", type=["wav"])
        else:
            audio_source = st.audio_input("Record vehicle passage sound (e.g. 5 to 10 seconds for streaming)")
            
        if audio_source is not None:
            st.info("Audio source captured successfully.")
            
            # Select monitoring mode
            st.subheader("2. Select Surveillance Mode")
            mode = st.radio(
                "Inference Pipeline", 
                ["🎯 Spot Classifier (Single 3.0s Clip)", "🛡️ Continuous Surveillance Stream (Sliding Window)"], 
                help="Spot classification standardizes input to 3.0s. Streaming mode runs a rolling sliding window over longer files."
            )
            
            # Temporary file creation to load using Librosa
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp_file:
                audio_bytes = audio_source.read() if hasattr(audio_source, 'read') else audio_source.getvalue()
                tmp_file.write(audio_bytes)
                tmp_path = tmp_file.name
                
            run_btn = st.button("⚡ Execute Surveillance Signature", use_container_width=True)
            
            if run_btn:
                if model is None or scaler is None:
                    st.error("Assets are not fully loaded. Check model checkpoints.")
                else:
                    with st.spinner("Processing tactical signature..."):
                        try:
                            # Load the full raw audio signal first
                            y_full, sr = librosa.load(tmp_path, sr=config.SAMPLE_RATE, mono=config.MONO)
                            
                            # Clean up temporary file
                            os.unlink(tmp_path)
                            
                            if mode == "🎯 Spot Classifier (Single 3.0s Clip)":
                                # Standardize to exactly 3.0s (pad or trim)
                                target_length = int(config.SAMPLE_RATE * config.AUDIO_DURATION)
                                if len(y_full) < target_length:
                                    y = np.pad(y_full, (0, target_length - len(y_full)), mode='constant')
                                else:
                                    y = y_full[:target_length]
                                    
                                if np.max(np.abs(y)) > 0:
                                    y = y / np.max(np.abs(y))
                                    
                                # Extract spectrogram and handcrafted features
                                log_mel, handcrafted = extract_features(y)
                                handcrafted_norm = scaler.transform(handcrafted.reshape(1, -1)).squeeze(0)
                                
                                # Prepare PyTorch Tensors
                                log_mel_tensor = torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
                                handcrafted_tensor = torch.tensor(handcrafted_norm, dtype=torch.float32).unsqueeze(0)
                                
                                # Run Model
                                with torch.no_grad():
                                    logits = model(log_mel_tensor, handcrafted_tensor)
                                    probs = torch.softmax(logits, dim=1).squeeze(0).numpy()
                                    
                                pred_idx = np.argmax(probs)
                                predicted_class = config.CLASSES[pred_idx]
                                confidence = probs[pred_idx]
                                
                                # Store in session state to persist
                                st.session_state['mode'] = "spot"
                                st.session_state['pred_class'] = predicted_class
                                st.session_state['confidence'] = confidence
                                st.session_state['probs'] = probs
                                st.session_state['y'] = y
                                st.session_state['log_mel'] = log_mel
                                st.session_state['has_pred'] = True
                                
                            else:
                                # --- CONTINUOUS SURVEILLANCE SLIDING WINDOW MODE ---
                                window_size = int(config.SAMPLE_RATE * 3.0) # 3-second window
                                step_size = int(config.SAMPLE_RATE * 0.5)   # 0.5-second step
                                
                                if len(y_full) < window_size:
                                    # Pad short signal to 3 seconds
                                    y_full = np.pad(y_full, (0, window_size - len(y_full)), mode='constant')
                                    
                                timestamps = []
                                predictions = []
                                confidences = []
                                all_probs_history = []
                                
                                 # Slide the window across the full signal
                                num_windows = int((len(y_full) - window_size) / step_size) + 1
                                for i in range(num_windows):
                                    start = i * step_size
                                    end = start + window_size
                                    y_win = y_full[start:end]
                                    
                                    # Normalize window amplitude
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
                                            
                                    timestamps.append(start / config.SAMPLE_RATE)
                                    predictions.append(config.CLASSES[pred_idx])
                                    confidences.append(probs[pred_idx])
                                    all_probs_history.append(probs)
                                    
                                # Store session state for streaming mode
                                st.session_state['mode'] = "surveillance"
                                st.session_state['timestamps'] = timestamps
                                st.session_state['predictions'] = predictions
                                st.session_state['confidences'] = confidences
                                st.session_state['all_probs_history'] = np.array(all_probs_history)
                                st.session_state['y_full'] = y_full
                                st.session_state['has_pred'] = True
                                
                        except Exception as e:
                            st.error(f"Surveillance execution error: {e}")
                            st.exception(e)
        else:
            if input_method == "📂 Upload WAV File":
                st.write("Please upload a WAV file to start analysis.")
            else:
                st.write("Please click record above and capture sound to start analysis.")
            
    with col2:
        st.subheader("3. Surveillance Output Dashboard")
        
        if st.session_state.get('has_pred', False):
            run_mode = st.session_state.get('mode', 'spot')
            
            if run_mode == "spot":
                pred_class = st.session_state['pred_class']
                confidence = st.session_state['confidence']
                probs = st.session_state['probs']
                y = st.session_state['y']
                log_mel = st.session_state['log_mel']
                
                # Predict Banner
                st.markdown(f"""
                    <div class="pred-banner" style="background: linear-gradient(90deg, #10b981 0%, #059669 100%); box-shadow: 0 10px 15px -3px rgba(16, 185, 129, 0.3);">
                        🎯 SPOT PREDICTION: {pred_class.upper()} ({confidence*100:.2f}% Confidence)
                    </div>
                    """, unsafe_allow_html=True)
                
                # Bar Chart
                st.markdown("**Vehicle Probability Scale**")
                prob_df = pd.DataFrame({
                    'Vehicle Class': config.CLASSES,
                    'Probability': probs
                })
                st.bar_chart(data=prob_df, x='Vehicle Class', y='Probability', color='#10b981')
                
            else:
                # Continuous Surveillance Output
                timestamps = st.session_state['timestamps']
                predictions = st.session_state['predictions']
                confidences = st.session_state['confidences']
                all_probs_history = st.session_state['all_probs_history']
                y_full = st.session_state['y_full']
                
                st.markdown("""
                    <div class="pred-banner" style="background: linear-gradient(90deg, #ef4444 0%, #dc2626 100%); box-shadow: 0 10px 15px -3px rgba(239, 68, 68, 0.3);">
                        🛡️ ACTIVE MONITORING STREAM (Surveillance Event Log)
                    </div>
                    """, unsafe_allow_html=True)
                
                # Construct Event Log Table
                log_records = []
                for i in range(len(timestamps)):
                    cls = predictions[i]
                    conf = confidences[i]
                    
                    # Threat classification rules (tactical context)
                    if cls in ['truck', 'bus']:
                        threat = "⚠️ MEDIUM THREAT (Military Transport)"
                    elif cls == 'tram':
                        threat = "ℹ️ LOW THREAT (Civilian Infrastructure)"
                    elif cls == 'motorcycle':
                        threat = "⚡ HIGH THREAT (Fast Scout)"
                    elif cls == 'bicycle':
                        threat = "ℹ️ LOW THREAT (Static/Slow Scout)"
                    else:
                        threat = "ℹ️ LOW THREAT (Standard Passenger)"
                        
                    log_records.append({
                        'Time Step (s)': f"{timestamps[i]:.1f}s - {timestamps[i]+3.0:.1f}s",
                        'Detected Vehicle': cls.upper(),
                        'Confidence': f"{conf*100:.1f}%",
                        'Tactical Threat Level': threat
                    })
                
                log_df = pd.DataFrame(log_records)
                st.markdown("**Chronological Event Detections**")
                st.dataframe(log_df, use_container_width=True)
                
        else:
            st.info("Input sound recording and click 'Execute Surveillance Signature' on the left to show results.")

    # Show Signal Visualizations below if prediction exists
    if st.session_state.get('has_pred', False):
        st.markdown("---")
        st.subheader("4. Acoustic Stream Analytics")
        vis_col1, vis_col2 = st.columns(2)
        
        run_mode = st.session_state.get('mode', 'spot')
        
        with vis_col1:
            if run_mode == "spot":
                st.markdown("**Standardized Waveform (3.0s)**")
                y = st.session_state['y']
                fig, ax = plt.subplots(figsize=(6, 2.5), facecolor='#0e1117')
                time_axis = np.linspace(0, config.AUDIO_DURATION, len(y))
                ax.plot(time_axis, y, color='#10b981', alpha=0.9, lw=0.8)
                ax.set_facecolor('#1e293b')
                ax.set_xlabel('Time (s)', color='#e2e8f0', fontsize=8)
                ax.set_ylabel('Amplitude', color='#e2e8f0', fontsize=8)
                ax.tick_params(colors='#e2e8f0', labelsize=8)
                ax.grid(True, color='#475569', alpha=0.3)
                ax.set_xlim(0, config.AUDIO_DURATION)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.markdown("**Full Acoustic Stream Amplitude Waveform**")
                fig, ax = plt.subplots(figsize=(6, 2.5), facecolor='#0e1117')
                time_axis = np.linspace(0, len(y_full)/config.SAMPLE_RATE, len(y_full))
                ax.plot(time_axis, y_full, color='#ef4444', alpha=0.9, lw=0.6)
                ax.set_facecolor('#1e293b')
                ax.set_xlabel('Time (s)', color='#e2e8f0', fontsize=8)
                ax.set_ylabel('Amplitude', color='#e2e8f0', fontsize=8)
                ax.tick_params(colors='#e2e8f0', labelsize=8)
                ax.grid(True, color='#475569', alpha=0.3)
                ax.set_xlim(0, len(y_full)/config.SAMPLE_RATE)
                plt.tight_layout()
                st.pyplot(fig)
            
        with vis_col2:
            if run_mode == "spot":
                st.markdown("**Log-Mel Spectrogram (Spatial-Temporal Branch)**")
                log_mel = st.session_state['log_mel']
                fig, ax = plt.subplots(figsize=(6, 2.5), facecolor='#0e1117')
                img = librosa.display.specshow(
                    log_mel, sr=config.SAMPLE_RATE, hop_length=config.HOP_LENGTH, 
                    x_axis='time', y_axis='mel', ax=ax, cmap='viridis'
                )
                ax.set_facecolor('#1e293b')
                ax.tick_params(colors='#e2e8f0', labelsize=8)
                ax.set_xlabel('Time (s)', color='#e2e8f0', fontsize=8)
                ax.set_ylabel('Hz', color='#e2e8f0', fontsize=8)
                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.markdown("**Surveillance Timeline Trajectory Map**")
                # Plot probabilities over time steps
                fig, ax = plt.subplots(figsize=(6, 2.5), facecolor='#0e1117')
                for class_idx, class_name in enumerate(config.CLASSES):
                    ax.plot(
                        timestamps, 
                        all_probs_history[:, class_idx], 
                        label=class_name.upper(),
                        lw=1.5
                    )
                ax.set_facecolor('#1e293b')
                ax.set_xlabel('Time Step start (s)', color='#e2e8f0', fontsize=8)
                ax.set_ylabel('Signature Probability', color='#e2e8f0', fontsize=8)
                ax.tick_params(colors='#e2e8f0', labelsize=8)
                ax.set_ylim(0, 1.05)
                ax.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#e2e8f0', fontsize=6, loc='upper right')
                ax.grid(True, color='#475569', alpha=0.3)
                plt.tight_layout()
                st.pyplot(fig)

# --- TAB 2: TRAINING DIAGNOSTICS ---
with tab2:
    st.subheader("Model Training Curves & Evaluation Comparisons")
    
    # Read training logs dynamically
    log_path = os.path.join(config.LOGS_DIR, "training_log.txt")
    if os.path.exists(log_path):
        df_log = pd.read_csv(log_path)
        
        d_col1, d_col2 = st.columns(2)
        
        with d_col1:
            st.markdown("**Loss Curves**")
            fig, ax = plt.subplots(figsize=(6, 3), facecolor='#0e1117')
            ax.plot(df_log['epoch'], df_log['train_loss'], label='Train Loss', color='#38bdf8', lw=2)
            ax.plot(df_log['epoch'], df_log['val_loss'], label='Val Loss', color='#f43f5e', lw=2, linestyle='--')
            ax.set_facecolor('#1e293b')
            ax.set_xlabel('Epoch', color='#e2e8f0')
            ax.set_ylabel('Loss', color='#e2e8f0')
            ax.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#e2e8f0')
            ax.tick_params(colors='#e2e8f0')
            ax.grid(True, color='#475569', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            
        with d_col2:
            st.markdown("**Accuracy Curves**")
            fig, ax = plt.subplots(figsize=(6, 3), facecolor='#0e1117')
            ax.plot(df_log['epoch'], df_log['train_acc'], label='Train Accuracy', color='#38bdf8', lw=2)
            ax.plot(df_log['epoch'], df_log['val_acc'], label='Val Accuracy', color='#f43f5e', lw=2, linestyle='--')
            ax.set_facecolor('#1e293b')
            ax.set_xlabel('Epoch', color='#e2e8f0')
            ax.set_ylabel('Accuracy', color='#e2e8f0')
            ax.legend(facecolor='#1e293b', edgecolor='#334155', labelcolor='#e2e8f0')
            ax.tick_params(colors='#e2e8f0')
            ax.grid(True, color='#475569', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)
            
        st.markdown("**Epoch Log Entries Table**")
        st.dataframe(df_log, use_container_width=True)
        
    else:
        st.warning(f"Training log file not found at {log_path}. Ensure training has completed or started.")

    st.markdown("---")
    st.subheader("Baseline Model Benchmark Comparison")
    st.markdown("Comparing the Dual-Branch Feature Fusion model with standard single-representation baselines:")
    
    comparisons = pd.DataFrame({
        'Model Pipeline': [
            'MFCC + Dense Network (Baseline 1)',
            'Mel Spectrogram + Residual CNN (Baseline 2)',
            'Dual-Branch ResCNN/MLP (No Attention - Baseline 3)',
            'Proposed Dual-Branch Model (With Attention + Focal Loss)'
        ],
        'Feature Representations Used': [
            '1D Handcrafted Statistical Vector (260D)',
            '2D Log-Mel Spectrogram (128x130)',
            'Fusion: Mel Spectrogram + Handcrafted',
            'Fusion: Mel Spectrogram + Handcrafted + SE-Attention Block'
        ],
        'Target Accuracy': [
            '74.52%',
            '84.15%',
            '89.15%',
            '90.38% (Validation best)'
        ]
    })
    
    st.table(comparisons)

# --- TAB 3: ARCHITECTURE SPECS ---
with tab3:
    st.subheader("Dual-Branch Neural Network Fusion Design")
    
    st.markdown("""
    This project maps vehicle acoustic signatures by leveraging two separate feature representations processed in parallel:
    
    1. **Branch 1 (Spatial-Temporal Representation):**
       * Input: 2D Log-Mel Spectrogram shape `(1, 128, 130)`.
       * Path: Stacked 2D Residual Convolutional Blocks with batch normalization and downsampling.
       * Output: Global average pooling projects this spatial-temporal mapping to a flat `128D` embedding.
       
    2. **Branch 2 (Handcrafted Acoustic Summary Representation):**
       * Input: Flat 1D vector of length `260` containing mean and standard deviation over frames for MFCC (40), Delta MFCC, Delta-Delta MFCC, Spectral Contrast, Spectral Centroid, RMS, and Zero Crossing Rate.
       * Path: Multi-Layer Perceptron (MLP) with layer normalization, ReLU activation, and dropout.
       * Output: Projects features into matching `128D` embedding space.
       
    3. **Feature Fusion & Attention:**
       * Merging: Concatenates both embeddings to form a `256D` joint acoustic representation.
       * SE-Attention (Optional): Learns relative scale weights dynamically to focus on the most discriminative dimensions.
       * Classifier Head: Fully connected layer projection maps the joint embedding to target vehicle classes.
    """)
    
    st.markdown("---")
    st.subheader("Class-Balanced Focal Loss Optimization")
    st.markdown(r"""
    Vehicle occurrences in natural environments are extremely imbalanced. For instance, `car` counts dwarf rare `truck` and `bicycle` recordings.
    
    Standard Cross Entropy optimization collapses under imbalance. To prevent this, our training pipeline optimizes **Class-Balanced Focal Loss**:
    
    $$FL(p_t) = -\frac{1 - \beta}{1 - \beta^{N_c}} (1 - p_t)^\gamma \log(p_t)$$
    
    Where:
    * $\beta = 0.999$ scales the loss contribution inversely proportional to the effective sample count of class $c$.
    * $\gamma = 2.0$ dynamically suppresses loss contributions of majority classes (easy examples) and pushes model updates towards hard minority class classifications.
    """)
