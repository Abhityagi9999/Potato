# CNN Model Training Script (Potato Disease Classification)
import os
import tensorflow as tf
from tensorflow.keras import models, layers

# Hyperparameters
BATCH_SIZE = 32
IMAGE_SIZE = 256
CHANNELS = 3
EPOCHS = 10

# Dataset directories
base_dir = os.path.dirname(__file__)
dataset_dir = os.path.join(base_dir, 'Archive 35')
train_dir = os.path.join(dataset_dir, 'train')
val_dir = os.path.join(dataset_dir, 'validation')
test_dir = os.path.join(dataset_dir, 'test')

# Load image datasets directly from folders
print("Loading datasets...")
train_dataset = tf.keras.utils.image_dataset_from_directory(
    train_dir, seed=123, shuffle=True,
    image_size=(IMAGE_SIZE, IMAGE_SIZE), batch_size=BATCH_SIZE
)
val_dataset = tf.keras.utils.image_dataset_from_directory(
    val_dir, seed=123, shuffle=True,
    image_size=(IMAGE_SIZE, IMAGE_SIZE), batch_size=BATCH_SIZE
)
test_dataset = tf.keras.utils.image_dataset_from_directory(
    test_dir, seed=123, shuffle=False,
    image_size=(IMAGE_SIZE, IMAGE_SIZE), batch_size=BATCH_SIZE
)

class_names = train_dataset.class_names
print(f"Classes found: {class_names}")

# Optimize pipeline performance with cache and prefetch
AUTOTUNE = tf.data.AUTOTUNE
train_dataset = train_dataset.cache().shuffle(1000).prefetch(buffer_size=AUTOTUNE)
val_dataset = val_dataset.cache().prefetch(buffer_size=AUTOTUNE)
test_dataset = test_dataset.cache().prefetch(buffer_size=AUTOTUNE)

# Data Augmentation (random flips, rotations, scaling)
data_augmentation = tf.keras.Sequential([
    layers.Resizing(IMAGE_SIZE, IMAGE_SIZE),
    layers.Rescaling(1.0 / 255),
    layers.RandomFlip("horizontal_and_vertical"),
    layers.RandomRotation(0.2),
])

# Build CNN Architecture
model = models.Sequential([
    # Input & Augmentation
    layers.Input(shape=(IMAGE_SIZE, IMAGE_SIZE, CHANNELS)),
    data_augmentation,

    # Block 1
    layers.Conv2D(32, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Block 2
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Block 3
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Block 4
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Block 5
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Block 6
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Fully Connected Layer & Output
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dense(len(class_names), activation='softmax')
])

# Compile model
model.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

model.summary()

# Train model
print("\nStarting training...")
history = model.fit(
    train_dataset,
    epochs=EPOCHS,
    validation_data=val_dataset
)

# Evaluate model on test data
print("\nEvaluating on test dataset...")
test_loss, test_accuracy = model.evaluate(test_dataset)
print(f"Test Accuracy: {test_accuracy * 100:.2f}%")

# Save trained model
models_dir = os.path.join(base_dir, 'models')
os.makedirs(models_dir, exist_ok=True)
model_path = os.path.join(models_dir, 'potato_disease_model.h5')
model.save(model_path)
print(f"Model saved successfully to: {model_path}")
