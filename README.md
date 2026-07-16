# Potato Disease AI Detection 🥔🧠

A fully responsive, deep-learning powered web application built with **Flask**, **TensorFlow/Keras**, and **Vanilla HTML/CSS/JS** with a glassmorphism design.

## Features
- Upload a potato leaf image and easily detect whether it suffers from **Early Blight**, **Late Blight**, or is **Healthy**.
- See **AI Confidence Scores** and dynamic visual warnings for various diseases.
- Engage with a **RAG-powered Chatbot Assistant** containing curated agricultural Q&A about the specific disease context using **scikit-learn**'s TF-IDF vectorization.
- Completely standalone and easily deployable format.

## Setup Instructions

### 1. Requirements
Ensure you have Python 3.9+ installed natively.
Install dependencies via pip:
```bash
pip install -r requirements.txt
```

### 2. Preparing the AI Model
Add your `Archive 35` dataset (Potato Leaf Image dataset separated into class folders) to the root directory.
Extract and train the internal model by running:
```bash
python train_model.py
```
*Note: A GPU is recommended for faster training, but CPU will work within 5-15 minutes!*

### 3. Launching the App
Simply run the Flask web server:
```bash
python app.py
```
Navigate to `http://127.0.0.1:5000` to interact with the GUI!

## Technologies used
- Machine Learning: `tensorflow`, `scikit-learn`, `numpy`, `pandas`
- Backend: `Flask`, `gunicorn`, `werkzeug`
- UI Design: Glassmorphism CSS design system

> Created intelligently by Claude 3.5 Sonnet Deepmind Agent.
