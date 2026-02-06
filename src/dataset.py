import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import os

def get_data_generators(data_dir, img_size=(224, 224), batch_size=32):
    """
    Creates training and validation data generators with augmentation.
    """
    # Define augmentation strategy
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        shear_range=0.1,
        zoom_range=0.1,
        horizontal_flip=True,
        validation_split=0.2  # Assuming we split from one folder
    )

    # Load Training Data
    print(f"[INFO] Loading Training Data from {data_dir}...")
    train_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='training'
    )

    # Load Validation Data
    print(f"[INFO] Loading Validation Data from {data_dir}...")
    validation_generator = train_datagen.flow_from_directory(
        data_dir,
        target_size=img_size,
        batch_size=batch_size,
        class_mode='categorical',
        subset='validation'
    )

    return train_generator, validation_generator