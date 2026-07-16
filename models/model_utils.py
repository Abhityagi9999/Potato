# ============================================================
# CNN MODEL LOADING & PREDICTION - Simple Version (No Classes)
# ============================================================
# Yeh file 2 kaam karti hai:
# 1. Trained CNN model (.h5 file) ko load karti hai
# 2. User ki uploaded image ko predict karti hai (disease detect)
# ============================================================

import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import Resizing, Rescaling, RandomFlip, RandomRotation
from PIL import Image


# ============================================================
# STEP 1: Fix for Keras version mismatch
# ============================================================
# Jab model train hua tha tab Keras ki purani version thi.
# Ab nayi version mein kuch extra settings (antialias, data_format)
# aati hain jo purana model samajh nahi paata.
# Isliye hum ek "safe" wrapper banate hain jo un extra settings
# ko hata deta hai taaki model load ho sake.
# ============================================================

# Yeh function kisi bhi Keras layer ko "safe" bana deta hai
def make_safe(layer_class):
    # Ek nayi layer banao jo purani layer jaisi hai
    # lekin extra settings ko ignore karti hai
    def safe_init(self, **kwargs):
        # Yeh 2 extra settings hata do (agar hain toh)
        kwargs.pop('antialias', None)    # Resizing layer ke liye
        kwargs.pop('data_format', None)  # RandomFlip layer ke liye
        # Ab original layer ko bana do baki settings ke saath
        layer_class.__init__(self, **kwargs)

    # Nayi safe layer return karo
    SafeLayer = type('Safe' + layer_class.__name__, (layer_class,), {'__init__': safe_init})
    return SafeLayer

# In 4 layers ko safe banana zaroori hai kyunki yeh model training
# mein use hui thi aur inhi mein version mismatch hota hai
safe_custom_objects = {
    'Resizing': make_safe(Resizing),
    'Rescaling': make_safe(Rescaling),
    'RandomFlip': make_safe(RandomFlip),
    'RandomRotation': make_safe(RandomRotation),
}


# ============================================================
# STEP 2: Model load karo (sirf 1 baar)
# ============================================================
# Model file bahut badi hoti hai (~50MB), isliye baar baar
# load karna slow hoga. Toh hum ek variable mein store kar
# lete hain - pehli baar load hoga, baad mein wahi use hoga.
# ============================================================

loaded_model = None  # Yahan model store hoga
model_file_path = os.path.join(os.path.dirname(__file__), 'potato_disease_model.h5')

def load_cnn_model():
    """Model ko load karo (sirf pehli baar)"""
    global loaded_model

    # Agar model pehle se loaded hai, toh dobara mat load karo
    if loaded_model is not None:
        return loaded_model

    # Check karo ki model file exist karti hai ya nahi
    if not os.path.exists(model_file_path):
        raise FileNotFoundError(
            f"Model file nahi mili: {model_file_path}\n"
            f"Pehle train_model.py run karo!"
        )

    # Model load karo safe settings ke saath
    loaded_model = load_model(model_file_path, custom_objects=safe_custom_objects)
    print("CNN Model successfully loaded!")
    return loaded_model


# ============================================================
# STEP 3: Class names define karo
# ============================================================
# Yeh exactly wahi names hain jo "Archive 35/train/" folder
# ke andar ke subfolder names hain. Keras inhe alphabetical
# order mein sort karta hai, isliye yeh order fix hai.
# ============================================================

CLASS_NAMES = [
    "Potato_Early_Blight_Leaf",   # Index 0
    "Potato_Healthy_Leaf",         # Index 1
    "Potato_Late_Blight_leaf"      # Index 2
]


# ============================================================
# STEP 4: Image ko CNN ke liye tayyaar karo (preprocessing)
# ============================================================
# CNN ko exact same format mein image chahiye jaisi training
# mein di gayi thi. Training mein humne 256x256 size use kiya
# tha, isliye yahan bhi 256x256 resize karna zaroori hai.
# ============================================================

def preprocess_image(image_path):
    """Image file ko CNN input format mein convert karo"""

    # Step 4a: Image open karo aur RGB mein convert karo
    # (kuch images grayscale ya RGBA hoti hain, CNN ko RGB chahiye)
    img = Image.open(image_path).convert('RGB')

    # Step 4b: Image ko 256x256 pixels mein resize karo
    # (Training mein bhi 256x256 use hua tha)
    img = img.resize((256, 256))

    # Step 4c: Image ko numpy array mein convert karo
    # (CNN numbers ke saath kaam karta hai, pixels nahi)
    # Yeh ek 3D array banega: (256, 256, 3) = height x width x RGB
    img_array = np.array(img)

    # Step 4d: Ek extra dimension add karo batch ke liye
    # CNN ko input shape chahiye: (batch_size, height, width, channels)
    # Hum sirf 1 image bhej rahe hain, toh batch_size = 1
    # Shape: (256, 256, 3) --> (1, 256, 256, 3)
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


# ============================================================
# STEP 5: Disease predict karo
# ============================================================
# Yeh main function hai jo image leke disease bataata hai.
# ============================================================

def predict_disease(image_path):
    """Image ka disease predict karo - returns (class_name, confidence)"""

    # Step 5a: Model load karo
    model = load_cnn_model()

    # Step 5b: Image ko preprocess karo
    img_array = preprocess_image(image_path)

    # Step 5c: Model se prediction lo
    # model.predict() ek array return karta hai jismein har class
    # ki probability hoti hai. Example output:
    # [[0.02, 0.95, 0.03]] = 2% Early Blight, 95% Healthy, 3% Late Blight
    # verbose=0 matlab console pe progress bar mat dikhao
    predictions = model.predict(img_array, verbose=0)

    # Step 5d: Sabse zyada probability wali class dhundho
    # np.argmax = sabse bada number ka index dhundho
    # np.max = sabse bada number nikalo (confidence score)
    predicted_class_index = np.argmax(predictions[0])  # Example: 1 (Healthy)
    confidence = np.max(predictions[0])                 # Example: 0.95 (95%)

    # Step 5e: Index se class name lo
    predicted_class_name = CLASS_NAMES[predicted_class_index]  # Example: "Potato_Healthy_Leaf"

    return predicted_class_name, float(confidence)
