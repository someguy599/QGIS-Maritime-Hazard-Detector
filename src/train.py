import os
import torch
from ultralytics import YOLO

def train_model(epochs=50, batch_size=8):
    """
    Trains a YOLO model on the prepared dataset.
    """
    yaml_path = os.path.abspath("data.yaml")
    if not os.path.exists(yaml_path):
        print(f"Error: {yaml_path} not found! Please run 'python src/prepare_dataset.py' first to organize your dataset and create the data.yaml configuration.")
        return

    # Auto-detect best hardware accelerator (MPS on Mac, CUDA on Windows/Linux, CPU fallback)
    if torch.backends.mps.is_available():
        device = "mps"
        print("Apple Silicon GPU (MPS) acceleration detected. Training will run on GPU!")
    elif torch.cuda.is_available():
        device = 0
        print("NVIDIA GPU (CUDA) detected. Training will run on GPU!")
    else:
        device = "cpu"
        print("No GPU accelerator detected. Training will run on CPU.")

    print("Loading pre-trained YOLO11 Small model...")
    # Load a pretrained model (YOLO11 Small has more parameters for better accuracy)
    model = YOLO("models/yolo11s.pt")

    print(f"Starting training on {yaml_path} for {epochs} epochs...")
    results = model.train(
        data=yaml_path,
        epochs=epochs,
        imgsz=640,
        batch=batch_size,
        device=device,
        project="runs/detect",
        name="hazard_detector",
        exist_ok=True
    )
    
    print("--------------------------------------------------")
    print("Training finished successfully!")
    print(f"Best model weights saved to: {os.path.abspath('runs/detect/hazard_detector/weights/best.pt')}")
    print("--------------------------------------------------")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Train YOLO model on maritime hazards.")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs.")
    parser.add_argument("--batch", type=int, default=8, help="Batch size.")
    args = parser.parse_args()
    
    train_model(epochs=args.epochs, batch_size=args.batch)
