import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
import numpy as np
import os # Import os for path joining

# --- 1. Configuration ---

# **IMPORTANT: Path used for loading the data**
# The utility function will recursively look inside this path for sub-folders (classes).
DATA_PATH = r"C:\Users\hp\Desktop\traffic_sign_recognition-main\crop_dataset\crop_dataset"

# Hyperparameters
IMAGE_SIZE = (30, 30)
BATCH_SIZE = 64
SEED = 42
EPOCHS = 15
MODEL_FILENAME = 'traffic_sign_classifier.h5'

# Set a random seed for reproducibility
tf.random.set_seed(SEED)
np.random.seed(SEED)

print(f"TensorFlow Version: {tf.__version__}")
print("-" * 50)


# --- 2. Load and Split Data from Directory (FIXED LOGIC) ---

# Split percentages: Train=70%, Validation=15%, Test=15%

print("Loading data from directory and performing 70/15/15 split...")

# First pass: Get 85% for Training/Validation (`training`) and 15% for Test (`validation`)
initial_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_PATH,
    labels='inferred',
    label_mode='categorical',
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED,
    validation_split=0.15, # Reserves 15% of total data for subset='validation'
    subset='training'
)

test_ds = tf.keras.utils.image_dataset_from_directory(
    DATA_PATH,
    labels='inferred',
    label_mode='categorical',
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    seed=SEED,
    validation_split=0.15,
    subset='validation' # This is our final Test set (15%)
)

NUM_CLASSES = len(initial_ds.class_names)
print(f"Found {NUM_CLASSES} classes (sub-folders).")


# Second pass: Split the 85% (initial_ds) into Train (70%) and Validation (15%)
VAL_SIZE_RELATIVE = 0.15 / 0.85 # The validation size relative to the 85% initial set

# Get the total number of batches in initial_ds as a standard Python integer (FIX)
initial_batches_tensor = tf.data.experimental.cardinality(initial_ds)
# Check if cardinality is known (not -2). If so, convert to Python int.
if initial_batches_tensor.numpy() == tf.data.experimental.INFINITE_CARDINALITY:
    raise ValueError("Dataset cardinality is infinite. Cannot split.")
elif initial_batches_tensor.numpy() == tf.data.experimental.UNKNOWN_CARDINALITY:
     print("Warning: Dataset cardinality is unknown. Proceeding with potentially inexact split.")
     # For unknown cardinality, we must skip manual calculation and rely on TF's handling
     val_ds = initial_ds.take(int(len(initial_ds)*VAL_SIZE_RELATIVE)) # Attempt using len() but it might still fail
else:
    initial_batches = int(initial_batches_tensor.numpy())
    
    # Calculate the number of batches for the validation set (must be an integer)
    val_batches_count = int(VAL_SIZE_RELATIVE * initial_batches)

    # Use take() and skip() to create the train and validation subsets
    val_ds = initial_ds.take(val_batches_count)
    train_ds = initial_ds.skip(val_batches_count)
    
    print(f"Total batches in Training/Validation pool (85%): {initial_batches}")
    print(f"Validation batches allocated: {val_batches_count} (~15% of total)")
    print(f"Training batches allocated: {initial_batches - val_batches_count} (~70% of total)")

print("-" * 50)


# --- 3. Preprocessing and Caching ---

# Function to scale pixel values from [0, 255] to [0, 1]
def preprocess(image, label):
    return image / 255.0, label

# Apply preprocessing and optimize loading with caching
train_ds = train_ds.map(preprocess).cache().prefetch(buffer_size=tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess).cache().prefetch(buffer_size=tf.data.AUTOTUNE)
test_ds = test_ds.map(preprocess).cache().prefetch(buffer_size=tf.data.AUTOTUNE)


# --- 4. Define the CNN Model Architecture ---

def create_cnn_model():
    model = Sequential([
        # 1st Conv Block
        Conv2D(32, (5, 5), activation='relu', input_shape=(*IMAGE_SIZE, 3)),
        MaxPooling2D(pool_size=(2, 2)),
        
        # 2nd Conv Block
        Conv2D(64, (3, 3), activation='relu'),
        MaxPooling2D(pool_size=(2, 2)),
        
        # Classification Head
        Flatten(),
        Dropout(0.5), 
        Dense(128, activation='relu'),
        
        # Output layer
        Dense(NUM_CLASSES, activation='softmax') 
    ])
    return model

model = create_cnn_model()

# Compile the model
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Model Summary:")
model.summary()
print("-" * 50)


# --- 5. Train the Model ---

print(f"Starting model training for {EPOCHS} epochs...")

# Use the 'val_ds' for monitoring performance during training
history = model.fit(
    train_ds, 
    validation_data=val_ds,
    epochs=EPOCHS,
    verbose=1
)

print("-" * 50)
print("Training complete.")


# --- 6. Test Model and Print Final Accuracy ---

print("Evaluating model performance on the unseen TEST set (15% of the data)...")

# Evaluate on the dedicated test dataset
loss, accuracy = model.evaluate(test_ds, verbose=0)

print("=" * 50)
print("✅ FINAL MODEL ACCURACY")
print(f"Test Loss: {loss:.4f}")
print(f"Test Accuracy: {accuracy*100:.2f}%")
print("=" * 50)


# --- 7. Save the Trained Model ---

try:
    # Save the model to the current directory
    model.save(MODEL_FILENAME)
    print(f"\nModel successfully created and saved to disk as: {MODEL_FILENAME}")
except Exception as e:
    print(f"\nCould not save the model. Error: {e}")