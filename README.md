# Acoustic Vehicle Classification using Deep Learning

An end-to-end acoustic vehicle classification project developed during my internship at DEAL, Defence Research and Development Organisation (DRDO).

The system analyzes vehicle audio signatures and classifies them using a dual-branch deep learning approach combining log-Mel spectrogram representations with handcrafted acoustic features.

## Project Overview

The project explores acoustic vehicle recognition using deep learning and signal-processing techniques. It includes audio preprocessing, feature extraction, model inference, experimental benchmarking, and web-based interfaces for interacting with the classification system.

## Key Features

- Acoustic vehicle classification from WAV audio
- Log-Mel spectrogram based feature representation
- Handcrafted acoustic feature integration
- Dual-branch neural network architecture
- PyTorch-based inference pipeline
- 3-second spot classification
- Continuous surveillance using sliding-window inference
- Flask-based backend API
- Streamlit-based interactive interface
- Multi-seed model evaluation and benchmarking
- Experiments with LDAM and Balanced Softmax for class imbalance

## Tech Stack

Python, PyTorch, Librosa, NumPy, Pandas, Scikit-learn, Flask, Streamlit, Matplotlib, SoundFile

## Repository Structure

Acoustic-Vehicle-Classification/
- backend/
  - app.py
  - config.py
  - analyze_dist.py
  - requirements.txt
  - logs/
- frontend/
  - app_streamlit.py
  - templates/
- FINAL_REPORT_PACKAGE.md
- README.md

## Application

This project demonstrates an end-to-end Python and machine-learning workflow covering audio signal processing, feature engineering, deep-learning inference, experimental evaluation, backend development, and interactive application development.

## Note

Large datasets, trained model checkpoints, and internship-related internal resources are intentionally excluded from this public repository.

This repository contains the shareable application code, configuration, experimental results, and project documentation.

## Author

Abhinav Bhidyan  
B.Tech Computer Science Engineering (Data Science)  
UPES, Dehradun