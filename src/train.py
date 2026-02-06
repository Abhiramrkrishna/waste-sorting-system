import argparse
import sys
import os

# Ensure we can import dataset and model modules regardless of where script is run
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from dataset import get_data_generators
from model import build_model, unfreeze_model
from tensorflow.keras.optimizers import Adam

def main(data_dir, epochs):
    # 1. Setup Data
    train_gen, val_gen = get_data_generators(data_dir)

    # 2. Build Model
    print("[INFO] Building Model...")
    model = build_model(num_classes=train_gen.num_classes)
    
    # 3. Compile (Feature Extraction Phase)
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    # 4. Train (Feature Extraction)
    print(f"[INFO] Starting Feature Extraction Training for {epochs // 2} epochs...")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs // 2
    )

    # 5. Fine Tuning Phase
    print("[INFO] Unfreezing layers for Fine Tuning...")
    model = unfreeze_model(model)
    
    # Recompile with lower learning rate for fine-tuning
    model.compile(
        optimizer=Adam(learning_rate=0.0001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    print(f"[INFO] Starting Fine Tuning for remaining {epochs // 2} epochs...")
    model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=epochs // 2
    )
    
    # 6. Save
    model.save('waste_sorting_model.h5')
    print("[INFO] Model saved as waste_sorting_model.h5")

if __name__ == "__main__":
    # Example usage: python src/train.py --data_dir ./data --epochs 10
    parser = argparse.ArgumentParser(description="Train the Waste Sorting Model")
    parser.add_argument('--data_dir', type=str, required=True, help='Path to dataset directory containing class folders')
    parser.add_argument('--epochs', type=int, default=10, help='Total number of epochs (split between feature extraction and fine tuning)')
    args = parser.parse_args()
    
    main(args.data_dir, args.epochs)