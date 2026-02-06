import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten, Dropout
from tensorflow.keras.optimizers import Adam

def build_model(input_shape=(224, 224, 3), num_classes=2):
    """
    Builds a VGG16-based transfer learning model.
    """
    # Load VGG16 without the top classification layers
    base_model = VGG16(
        weights='imagenet', 
        include_top=False, 
        input_shape=input_shape
    )

    # Freeze the base model initially
    base_model.trainable = False

    # Create the new model on top
    model = Sequential([
        base_model,
        Flatten(),
        Dense(200, activation='relu'),
        Dropout(0.3), # Added dropout for robustness
        Dense(50, activation='relu'),
        Dense(num_classes, activation='softmax')
    ])

    return model

def unfreeze_model(model, num_layers_to_unfreeze=4):
    """
    Unfreezes the top N layers of the base model for fine-tuning.
    """
    # The first layer is the VGG16 base
    base_model = model.layers[0]
    base_model.trainable = True

    # Freeze all layers except the last N
    for layer in base_model.layers[:-num_layers_to_unfreeze]:
        layer.trainable = False
        
    print(f"[INFO] Model unfreezed. Last {num_layers_to_unfreeze} layers are trainable.")
    return model