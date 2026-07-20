import os
from ultralytics import YOLO

def export_to_onnx(model_path):
    if not os.path.exists(model_path):
        print(f"Error: Weights file not found at {model_path}")
        return False
        
    print(f"Loading PyTorch model from {model_path}...")
    model = YOLO(model_path)
    
    print("Exporting model to ONNX format (input image size: 640x640)...")
    # This saves the model as best.onnx in the same directory as best.pt
    onnx_path = model.export(format="onnx", imgsz=640, opset=12)
    print(f"ONNX model successfully saved to: {onnx_path}")
    
    # Copy ONNX model to the models folder
    dest_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../models/best.onnx"))
    try:
        import shutil
        shutil.copy2(onnx_path, dest_path)
        print(f"Copied ONNX model to models folder: {dest_path}")
    except Exception as e:
        print(f"Warning: Could not copy ONNX file to models folder: {e}")
        
    return True

if __name__ == "__main__":
    weights_path = "runs/detect/runs/detect/hazard_detector/weights/best.pt"
    export_to_onnx(weights_path)
