# ============================================================
# FLASK WEB APP - Potato Disease AI
# ============================================================
# Yeh main file hai jo poori web application chalati hai.
# Routes:
#   /          = Home page
#   /upload    = Image upload page
#   /predict   = Image prediction (CNN)
#   /chat/<x>  = Chatbot page
#   /api/chat  = Chatbot API (Groq LLM)
# ============================================================

import os
from flask import Flask, render_template, request, jsonify
from werkzeug.utils import secure_filename

# Apne modules import karo
from models.model_utils import predict_disease
from utils.rag_system import load_qa_data, get_answer_from_groq

# ============================================================
# Flask app setup
# ============================================================
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'static', 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB max file size

# Upload folder banao agar nahi hai
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# QA database load karo (sirf ek baar, jab app start ho)
csv_path = os.path.join(os.path.dirname(__file__), 'QA', 'QA.csv')
load_qa_data(csv_path)

# ============================================================
# Name mappings
# ============================================================
# Model ke class names --> Display friendly names
display_name_map = {
    "Potato_Early_Blight_Leaf": "Early Blight",
    "Potato_Healthy_Leaf": "Healthy",
    "Potato_Late_Blight_leaf": "Late Blight"
}

# Model ke class names --> CSV label names
csv_label_map = {
    "Potato_Early_Blight_Leaf": "Potato___Early_Blight",
    "Potato_Healthy_Leaf": "Potato___Healthy",
    "Potato_Late_Blight_leaf": "Potato___Late_Blight"
}


# ============================================================
# ROUTE 1: Home Page
# ============================================================
@app.route('/')
def index():
    return render_template('index.html')


# ============================================================
# ROUTE 2: Upload Page
# ============================================================
@app.route('/upload')
def upload():
    return render_template('upload.html')


# ============================================================
# ROUTE 3: Prediction (CNN se disease detect karo)
# ============================================================
@app.route('/predict', methods=['POST'])
def predict():
    # Check: File upload hui hai ya nahi
    if 'file' not in request.files:
        return "No file part", 400

    file = request.files['file']
    if file.filename == '':
        return "No selected file", 400

    if file:
        # File save karo
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # CNN model se prediction lo
            prediction, confidence = predict_disease(filepath)

            # Friendly names mein convert karo
            display_name = display_name_map.get(prediction, prediction)
            csv_label = csv_label_map.get(prediction, prediction)

            # Result page dikhao
            return render_template('result.html',
                                   disease_name=display_name,
                                   csv_label=csv_label,
                                   confidence=f"{confidence*100:.2f}",
                                   image_file=filename)
        except Exception as e:
            return f"Error during prediction: {str(e)}", 500


# ============================================================
# ROUTE 4: Chat Page
# ============================================================
@app.route('/chat/<disease_label>')
def chat(disease_label):
    display_name = disease_label.replace('Potato___', '').replace('_', ' ')
    return render_template('chat.html',
                           disease_label=disease_label,
                           disease_display_name=display_name)


# ============================================================
# ROUTE 5: Chat API (RAG + Groq LLM)
# ============================================================
@app.route('/api/chat', methods=['POST'])
def api_chat():
    data = request.json
    query = data.get('query')
    label = data.get('label')
    display_name = data.get('display_name', label)

    if not query or not label:
        return jsonify({'error': 'Missing query or label'}), 400

    try:
        # RAG + Groq se answer lo
        answer = get_answer_from_groq(query, label, display_name)
        return jsonify({'answer': answer})
    except Exception as e:
        return jsonify({'error': str(e)}), 500


# ============================================================
# App start karo
# ============================================================
if __name__ == '__main__':
    app.run(debug=True)
