# Flask Web App - Potato Disease AI
import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename
from models.model_utils import predict_disease
from utils.rag_system import load_qa_data, get_answer_from_groq

# Flask server banao
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024

# Uploads folder banao agar nahi hai
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# FAISS Vector Database load karo (ek baar server start hone par)
csv_path = os.path.join(os.path.dirname(__file__), 'QA', 'QA.csv')
load_qa_data(csv_path)

# CNN model ke raw naam ko user-friendly naam me convert karne ke liye
display_name_map = {
    "Potato_Early_Blight_Leaf": "Early Blight",
    "Potato_Healthy_Leaf": "Healthy",
    "Potato_Late_Blight_leaf": "Late Blight"
}

# CNN model ke naam ko CSV label me convert karne ke liye
csv_label_map = {
    "Potato_Early_Blight_Leaf": "Potato___Early_Blight",
    "Potato_Healthy_Leaf": "Potato___Healthy",
    "Potato_Late_Blight_leaf": "Potato___Late_Blight"
}


# Home Page
@app.route('/')
def index():
    return render_template('index.html')


# Upload Page
@app.route('/upload')
def upload():
    return render_template('upload.html')


# CNN Prediction - User ki photo lekar bimari batao
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return "No file part", 400

    file = request.files['file']
    if file.filename == '':
        return "No selected file", 400

    if file:
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            prediction, confidence = predict_disease(filepath)
            display_name = display_name_map.get(prediction, prediction)
            csv_label = csv_label_map.get(prediction, prediction)

            return render_template('result.html',
                                   disease_name=display_name,
                                   csv_label=csv_label,
                                   confidence=f"{confidence*100:.2f}",
                                   image_file=filename)
        except Exception as e:
            return f"Error during prediction: {str(e)}", 500


# Chatbot Page
@app.route('/chat/<disease_label>')
def chat(disease_label):
    display_name = disease_label.replace('Potato___', '').replace('_', ' ')
    return render_template('chat.html',
                           disease_label=disease_label,
                           disease_display_name=display_name)


# Chat API - FAISS + Groq se answer lo aur JSON me bhejo
@app.route('/api/chat', methods=['POST'])
def api_chat():
    data = request.json
    query = data.get('query')
    label = data.get('label')
    display_name = data.get('display_name', label)

    if not query or not label:
        return jsonify({'error': 'Missing query or label'}), 400

    try:
        answer = get_answer_from_groq(query, label, display_name)
        return jsonify({'answer': answer})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# Server start karo
if __name__ == '__main__':
    app.run(debug=True)
