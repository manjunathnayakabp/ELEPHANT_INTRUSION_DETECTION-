import tensorflow as tf
from tensorflow.keras import layers, models
import os

def build_tiny_cnn(input_shape=(64, 64, 3)):
    """
    Builds a lightweight Convolutional Neural Network.
    Small enough to run on a Raspberry Pi without draining the battery!
    """
    model = models.Sequential([
        # Layer 1: Look for basic shapes/lines in the spectrogram
        layers.Conv2D(16, (3, 3), activation='relu', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        
        # Layer 2: Look for more complex patterns (like the bright frequency bands)
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        
        # Layer 3: Flatten the image into a 1D list of numbers
        layers.Flatten(),
        
        # Layer 4: Make a decision based on those numbers
        layers.Dense(32, activation='relu'),
        
        # Output Layer: 1 node (0 = Background, 1 = Elephant)
        layers.Dense(1, activation='sigmoid')
    ])
    
    # Compile the model with standard settings for binary classification
    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

if __name__ == "__main__":
    print("Initializing Tiny-CNN Training Protocol...")
    
    # 1. Define where our images are
    DATA_DIR = "data/spectrograms/seismic"
    
    if not os.path.exists(DATA_DIR):
        print(f"Error: Could not find {DATA_DIR}. Please check your folder structure.")
        exit()

    # 2. Load the images from the folders
    # This automatically resizes them to 64x64 pixels to keep the AI fast
    print("Loading image dataset...")
    try:
        dataset = tf.keras.utils.image_dataset_from_directory(
            DATA_DIR,
            image_size=(64, 64),
            batch_size=16, # Train on 16 images at a time
            color_mode='rgb'
        )
    except Exception as e:
        print("Failed to load images. Do you have 'elephant' and 'background' subfolders?")
        exit()

    # 3. Build the AI Brain
    print("Building the AI Architecture...")
    model = build_tiny_cnn()
    model.summary() # Prints the architecture to the terminal

    # 4. Train the AI!
    # epochs=10 means it will look at the entire dataset 10 times to learn
    print("\n--- STARTING TRAINING ---")
    model.fit(dataset, epochs=10)
    print("--- TRAINING COMPLETE ---\n")

    # 5. Save the trained brain so we can use it later
    model.save("core/seismic_elephant_model.keras")
    print("Model saved successfully as 'core/seismic_elephant_model.keras'!")