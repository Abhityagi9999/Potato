# ============================================================
# CNN MODEL TRAINING - Simple Version (No Classes)
# ============================================================
# Yeh file CNN (Convolutional Neural Network) model train karti hai.
# CNN ek type ka Deep Learning model hai jo images ko samajh
# sakta hai. Hum isko potato ki leaf images pe train karenge
# taaki woh bata sake ki leaf healthy hai ya bimaar hai.
#
# Dataset Structure (Archive 35 folder):
#   Archive 35/
#     train/                    <-- Training images (model sikhega inse)
#       Potato_Early_Blight_Leaf/
#       Potato_Healthy_Leaf/
#       Potato_Late_Blight_leaf/
#     validation/               <-- Validation images (training ke beech check)
#     test/                     <-- Test images (final accuracy check)
# ============================================================

import os
import tensorflow as tf
from tensorflow.keras import models, layers

# ============================================================
# STEP 1: Settings define karo
# ============================================================

BATCH_SIZE = 32     # Ek baar mein kitni images model ko dikhani hain
IMAGE_SIZE = 256    # Har image ka size (256 x 256 pixels)
CHANNELS = 3        # RGB = 3 channels (Red, Green, Blue)
EPOCHS = 10         # Poora dataset kitni baar dikhana hai model ko

# Dataset ke folder paths
base_dir = os.path.dirname(__file__)
dataset_dir = os.path.join(base_dir, 'Archive 35')
train_dir = os.path.join(dataset_dir, 'train')
val_dir = os.path.join(dataset_dir, 'validation')
test_dir = os.path.join(dataset_dir, 'test')


# ============================================================
# STEP 2: Images load karo folders se
# ============================================================
# tf.keras.utils.image_dataset_from_directory() automatically:
# - Folders ke naam se labels bana deta hai (Early Blight = 0, Healthy = 1, etc.)
# - Images ko resize kar deta hai (256x256)
# - Batches bana deta hai (32 images per batch)
# ============================================================

print("Step 1: Loading image datasets...")

train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir,                          # Folder jahan training images hain
    seed=123,                           # Random seed (reproducibility ke liye)
    shuffle=True,                       # Images ko random order mein shuffle karo
    image_size=(IMAGE_SIZE, IMAGE_SIZE), # Har image 256x256 resize hogi
    batch_size=BATCH_SIZE               # 32 images per batch
)

val_dataset = tf.keras.utils.image_dataset_from_directory(
    val_dir,
    seed=123,
    shuffle=True,
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir,
    seed=123,
    shuffle=False,                      # Test mein shuffle mat karo
    image_size=(IMAGE_SIZE, IMAGE_SIZE),
    batch_size=BATCH_SIZE
)

# Dekho kitni classes hain
class_names = train_dataset.class_names
print(f"Found classes: {class_names}")
# Output: ['Potato_Early_Blight_Leaf', 'Potato_Healthy_Leaf', 'Potato_Late_Blight_leaf']


# ============================================================
# STEP 3: Data loading fast banao (caching + prefetching)
# ============================================================
# cache() = Images ko memory mein rakh lo, baar baar disk se mat padho
# prefetch() = Jab model ek batch train kar raha hai, tab agla batch
#              background mein ready karo (time bachta hai)
# ============================================================

AUTOTUNE = tf.data.AUTOTUNE  # TensorFlow khud decide kare kitna prefetch karna hai

train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)


# ============================================================
# STEP 4: Data Augmentation Pipeline
# ============================================================
# Data Augmentation = Images ko thoda modify karo taaki model
# zyada variety dekhe aur better seekhe. Example:
# - Image ko horizontally/vertically flip karo
# - Image ko thoda rotate karo
#
# Isse model zyada robust banta hai kyunki woh sirf ek angle
# se nahi, har angle se leaf identify karna seekhta hai.
#
# Rescaling(1./255) = Pixel values ko 0-255 se 0-1 range mein
# lao. Neural networks chhoti numbers ke saath better kaam
# karte hain.
# ============================================================

data_augmentation = tf.keras.Sequential([
    layers.Resizing(IMAGE_SIZE, IMAGE_SIZE),       # Confirm 256x256 size
    layers.Rescaling(1./255),                       # 0-255 --> 0-1
    layers.RandomFlip("horizontal_and_vertical"),   # Random flip
    layers.RandomRotation(0.2),                     # 20% rotation
])


# ============================================================
# STEP 5: CNN Model Architecture banao
# ============================================================
# CNN kaise kaam karta hai (simple explanation):
#
# 1. Conv2D Layer = Image mein patterns dhundho
#    - Pehli layer simple patterns dhundhe (edges, lines)
#    - Doosri layer complex patterns dhundhe (spots, rings)
#    - Teesri layer aur zyada complex patterns (leaf shape, disease marks)
#
# 2. MaxPooling2D = Image ko chhota karo (important parts rakho)
#    - Har baar image size aadha ho jaata hai
#    - Sirf important features bachte hain
#
# 3. Flatten = 2D image data ko 1D line mein convert karo
#
# 4. Dense = Final decision lo (konsi disease hai?)
#    - Softmax = Har class ki probability do
#    - Example output: [0.02, 0.95, 0.03]
#    - Matlab: 2% Early Blight, 95% Healthy, 3% Late Blight
# ============================================================

print("Step 2: Building CNN model...")

model = models.Sequential([
    # Data augmentation (training ke time images modify karo)
    data_augmentation,

    # Conv Block 1: Simple patterns dhundho (edges, colors)
    # 32 filters = 32 alag patterns simultaneously dhundhega
    # kernel_size (3,3) = 3x3 pixel ka chhota window slide hoga image pe
    layers.Conv2D(32, kernel_size=(3,3), activation='relu', input_shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)),
    layers.MaxPooling2D((2,2)),   # Image size: 128x128

    # Conv Block 2: Medium patterns dhundho (spots, textures)
    layers.Conv2D(64, kernel_size=(3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),   # Image size: 64x64

    # Conv Block 3: Complex patterns dhundho
    layers.Conv2D(64, kernel_size=(3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),   # Image size: 32x32

    # Conv Block 4
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),   # Image size: 16x16

    # Conv Block 5
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),   # Image size: 8x8

    # Conv Block 6: Sabse complex patterns (disease specific marks)
    layers.Conv2D(64, (3,3), activation='relu'),
    layers.MaxPooling2D((2,2)),   # Image size: 4x4

    # 2D features ko 1D mein convert karo
    layers.Flatten(),              # (4, 4, 64) --> (1024,) ek lambi line

    # Decision layer: 64 neurons se features combine karo
    layers.Dense(64, activation='relu'),

    # Final output: 3 classes ki probability
    # softmax = sabki probability ka sum = 1.0 (100%)
    layers.Dense(len(class_names), activation='softmax')
])


# ============================================================
# STEP 6: Model compile karo
# ============================================================
# compile() model ko batata hai:
# - optimizer='adam' = Weights kaise update karne hain (Adam best hai)
# - loss = Galti kaise measure karni hai
#   SparseCategoricalCrossentropy = Multi-class classification ke liye
# - metrics = Hum accuracy track karenge
# ============================================================

model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)


# ============================================================
# STEP 7: Model train karo
# ============================================================
# fit() = Model ko images dikha ke sikhao
# Har epoch mein:
# 1. Model training images dekhta hai
# 2. Prediction karta hai
# 3. Galti measure karta hai (loss)
# 4. Weights update karta hai (seekhta hai)
# 5. Validation images pe check karta hai (overfitting detect)
# ============================================================

print("Step 3: Training the CNN model (this may take a few minutes)...")

history = model.fit(
    train_dataset,          # Training data
    epochs=EPOCHS,          # 10 baar poora dataset dikhao
    validation_data=val_dataset  # Har epoch ke baad validation check
)


# ============================================================
# STEP 8: Trained model save karo
# ============================================================
# Model ko .h5 file mein save karo taaki dobara train na karna pade.
# App.py yeh saved model load karke predictions dega.
# ============================================================

models_dir = os.path.join(base_dir, 'models')
os.makedirs(models_dir, exist_ok=True)
model_path = os.path.join(models_dir, 'potato_disease_model.h5')
model.save(model_path)
print(f"Model saved to: {model_path}")


# ============================================================
# STEP 9: Test set pe final accuracy check karo
# ============================================================

print("Step 4: Evaluating on test set...")
scores = model.evaluate(test_dataset)
print(f"Test Loss: {scores[0]:.4f}")
print(f"Test Accuracy: {scores[1]*100:.2f}%")
print("Done! Model is ready to use.")
