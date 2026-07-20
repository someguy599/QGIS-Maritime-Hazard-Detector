import os
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from ultralytics import YOLO

# Class names matching our model
CLASSES = {
    0: "rock_covers_uncovers",
    1: "wreck",
    2: "obstruction",
    3: "mast",
    4: "underwater_rock",
    5: "wreck_awash"
}
CLASS_COLORS = {
    0: (239, 68, 68),   # Red
    1: (59, 130, 246),  # Blue
    2: (217, 70, 239),  # Magenta
    3: (16, 185, 129),  # Green
    4: (251, 191, 36),  # Yellow
    5: (6, 182, 212)    # Cyan
}

def calculate_iou(box1, box2):
    """
    Computes Intersection over Union (IoU) between two boxes [x1, y1, x2, y2].
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # Coordinates of intersection
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
        
    intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
    
    # Calculate areas
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - intersection_area
    
    return intersection_area / union_area

def global_nms(detections, iou_threshold=0.4):
    """
    Performs Non-Maximum Suppression on reconstructed global detections.
    detections: list of dicts: {'box': [x1, y1, x2, y2], 'conf': score, 'class_id': id}
    """
    if not detections:
        return []
        
    # Sort by confidence score descending
    detections = sorted(detections, key=lambda x: x['conf'], reverse=True)
    keep = []
    
    while len(detections) > 0:
        best = detections.pop(0)
        keep.append(best)
        
        # Filter out overlapping boxes of the same class
        remaining = []
        for det in detections:
            if det['class_id'] == best['class_id']:
                iou = calculate_iou(best['box'], det['box'])
                if iou < iou_threshold:
                    remaining.append(det)
            else:
                remaining.append(det)
        detections = remaining
        
    return keep

def run_full_inference(image_path, model_path, output_path, tile_size=640, overlap=100, conf_threshold=0.25):
    """
    Runs sliced inference on a large map and merges the detections.
    """
    if not os.path.exists(model_path):
        print(f"Error: Trained model weights not found at {model_path}. Please train your model first.")
        return
        
    print(f"Loading YOLO model: {model_path}...")
    model = YOLO(model_path)
    
    try:
        print(f"Opening full map image: {image_path}")
        img = Image.open(image_path)
        img.seek(0) # Make sure to read full resolution frame 0
        
        # Save original size and convert to RGB
        orig_w, orig_h = img.size
        print(f"Image dimension: {orig_w} x {orig_h}")
        
        if img.mode != 'RGB':
            img = img.convert('RGB')
            
        stride = tile_size - overlap
        global_detections = []
        
        # Calculate row and column counts for logging
        total_cols = int(np.ceil((orig_w - overlap) / stride))
        total_rows = int(np.ceil((orig_h - overlap) / stride))
        print(f"Slicing map into {total_cols}x{total_rows} (~{total_cols * total_rows}) overlapping patches...")
        
        # 1. Sliding window prediction
        y = 0
        while y < orig_h:
            y_start = y
            y_end = y + tile_size
            if y_end > orig_h:
                y_end = orig_h
                y_start = max(0, orig_h - tile_size)
                
            x = 0
            while x < orig_w:
                x_start = x
                x_end = x + tile_size
                if x_end > orig_w:
                    x_end = orig_w
                    x_start = max(0, orig_w - tile_size)
                
                # Crop tile
                tile = img.crop((x_start, y_start, x_end, y_end))
                
                # Run YOLO prediction on tile
                results = model.predict(tile, conf=conf_threshold, verbose=False)
                
                # Retrieve predictions and project coordinates back
                for result in results:
                    boxes = result.boxes
                    for box in boxes:
                        # Coordinates on tile
                        xyxy = box.xyxy[0].tolist() # [x1, y1, x2, y2]
                        conf = float(box.conf[0])
                        class_id = int(box.cls[0])
                        
                        # Project coordinates to original full image coordinates
                        global_x1 = x_start + xyxy[0]
                        global_y1 = y_start + xyxy[1]
                        global_x2 = x_start + xyxy[2]
                        global_y2 = y_start + xyxy[3]
                        
                        global_detections.append({
                            'box': [global_x1, global_y1, global_x2, global_y2],
                            'conf': conf,
                            'class_id': class_id
                        })
                
                if x_end == orig_w:
                    break
                x += stride
                
            if y_end == orig_h:
                break
            y += stride
            
        print(f"Total raw detections across all tiles: {len(global_detections)}")
        
        # 2. Apply global Non-Maximum Suppression (NMS) to merge overlapping detections
        print("Applying global Non-Maximum Suppression (NMS) to merge duplicate detections...")
        merged_detections = global_nms(global_detections, iou_threshold=0.3)
        print(f"Total unique detections after global NMS: {len(merged_detections)}")
        
        # 3. Draw detections on the original full image
        print("Drawing detected hazards on the full map...")
        annotated_img = img.copy()
        draw = ImageDraw.Draw(annotated_img)
        
        # Try loading a clean font, fallback to default
        try:
            font = ImageFont.truetype("Arial.ttf", 20)
        except IOError:
            font = ImageFont.load_default()
            
        for det in merged_detections:
            x1, y1, x2, y2 = det['box']
            conf = det['conf']
            class_id = det['class_id']
            
            label_text = f"{CLASSES.get(class_id, 'unknown')} {conf:.2f}"
            color = CLASS_COLORS.get(class_id, (255, 0, 0))
            
            # Draw bounding box
            draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
            
        # Draw Legend Key Box on the top-left corner
        print("Drawing legend key on the annotated map...")
        legend_x = 50
        legend_y = 50
        legend_w = 280
        legend_h = 160
        
        # Solid dark grey background box with a light grey outline
        draw.rectangle([legend_x, legend_y, legend_x + legend_w, legend_y + legend_h], fill=(21, 24, 33), outline=(45, 51, 74), width=3)
        
        try:
            legend_title_font = ImageFont.truetype("Arial.ttf", 20)
            legend_item_font = ImageFont.truetype("Arial.ttf", 16)
        except IOError:
            legend_title_font = ImageFont.load_default()
            legend_item_font = ImageFont.load_default()
            
        # Draw title
        draw.text((legend_x + 15, legend_y + 15), "HAZARD DETECTION KEY", fill=(255, 255, 255), font=legend_title_font)
        
        # Draw colored class markers
        for i, (cls_id, cls_name) in enumerate(CLASSES.items()):
            color = CLASS_COLORS[cls_id]
            item_y = legend_y + 50 + i * 25
            
            # Colored rectangle representing the border color
            draw.rectangle([legend_x + 15, item_y, legend_x + 35, item_y + 15], fill=color, outline=(255, 255, 255), width=1)
            # Text label
            draw.text((legend_x + 45, item_y - 2), cls_name.upper(), fill=(255, 255, 255), font=legend_item_font)
            
        # Save output image
        print(f"Saving final annotated map to: {output_path}...")
        annotated_img.save(output_path)
        print("Inference completed successfully!")
        
    except Exception as e:
        print(f"Error running inference: {e}", file=sys.stderr)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run full-map hazard detection inference.")
    parser.add_argument("--image", default="data/raw_charts/2403-0.tif", help="Input large map image path.")
    parser.add_argument("--model", default="runs/detect/hazard_detector/weights/best.pt", help="Trained YOLO weights path.")
    parser.add_argument("--output", default="data/detected_map.png", help="Path to save annotated output image.")
    args = parser.parse_args()
    
    # Ensure data dir exists
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    
    run_full_inference(args.image, args.model, args.output)
