import os
import sys
import glob
import re
from PIL import Image, ImageDraw, ImageFont

# Add root folder to python path to import model predictions
sys.path.append(os.path.abspath(os.path.dirname(__file__)))
from ultralytics import YOLO

# Paths configuration
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TILES_DIR = os.path.join(BASE_DIR, "data", "tiles")
OUTPUT_DIR = os.path.join(BASE_DIR, "comparison_results")
MODEL_PATH = os.path.join(BASE_DIR, "runs", "detect", "runs", "detect", "hazard_detector", "weights", "best.pt")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = {
    0: "rock_covers_uncovers",
    1: "wreck",
    2: "obstruction",
    3: "mast",
    4: "underwater_rock",
    5: "wreck_awash"
}

# RGB tuples for drawing
CLASS_COLORS = {
    0: (239, 68, 68),    # Red
    1: (59, 130, 246),   # Blue
    2: (217, 70, 239),   # Magenta
    3: (16, 185, 129),   # Green
    4: (251, 191, 36),   # Yellow
    5: (6, 182, 212)     # Cyan
}

def calculate_iou(box1, box2):
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
        
    area_i = (x2_i - x1_i) * (y2_i - y1_i)
    area_1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area_2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    area_u = area_1 + area_2 - area_i
    
    return area_i / area_u if area_u > 0 else 0.0

def run_sliding_window_predict(image_path, model, tile_size=640, overlap=100, conf_threshold=0.25):
    img = Image.open(image_path)
    img.seek(0)
    orig_w, orig_h = img.size
    
    if img.mode != 'RGB':
        img = img.convert('RGB')
        
    stride = tile_size - overlap
    raw_detections = []
    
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
                
            tile = img.crop((x_start, y_start, x_end, y_end))
            results = model.predict(tile, conf=conf_threshold, verbose=False)
            
            for result in results:
                for box in result.boxes:
                    xyxy = box.xyxy[0].tolist()
                    conf = float(box.conf[0])
                    class_id = int(box.cls[0])
                    
                    global_x1 = x_start + xyxy[0]
                    global_y1 = y_start + xyxy[1]
                    global_x2 = x_start + xyxy[2]
                    global_y2 = y_start + xyxy[3]
                    
                    raw_detections.append({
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
        
    return global_nms(raw_detections, iou_threshold=0.3)

def global_nms(detections, iou_threshold=0.3):
    if not detections:
        return []
    grouped = {}
    for d in detections:
        c = d['class_id']
        if c not in grouped:
            grouped[c] = []
        grouped[c].append(d)
        
    keep = []
    for c, dets in grouped.items():
        dets = sorted(dets, key=lambda x: x['conf'], reverse=True)
        while dets:
            best = dets.pop(0)
            keep.append(best)
            dets = [d for d in dets if calculate_iou(best['box'], d['box']) < iou_threshold]
    return keep

def load_ground_truth(map_id):
    ground_truth = []
    if map_id == "2403-0":
        glob_pattern = os.path.join(TILES_DIR, "tile_y*_x*.txt")
    else:
        glob_pattern = os.path.join(TILES_DIR, f"tile_{map_id}_y*_x*.txt")
        
    txt_files = glob.glob(glob_pattern)
    for txt_path in txt_files:
        filename = os.path.basename(txt_path)
        match = re.search(r'tile_.*y(\d+)_x(\d+)\.txt', filename)
        if not match:
            continue
        y_start = int(match.group(1))
        x_start = int(match.group(2))
        
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                class_id = int(parts[0])
                x_c_norm = float(parts[1])
                y_c_norm = float(parts[2])
                w_norm = float(parts[3])
                h_norm = float(parts[4])
                
                x_center = x_c_norm * 640.0
                y_center = y_c_norm * 640.0
                w_pixel = w_norm * 640.0
                h_pixel = h_norm * 640.0
                
                global_x1 = x_start + (x_center - w_pixel / 2.0)
                global_y1 = y_start + (y_center - h_pixel / 2.0)
                global_x2 = x_start + (x_center + w_pixel / 2.0)
                global_y2 = y_start + (y_center + h_pixel / 2.0)
                
                ground_truth.append({
                    'box': [global_x1, global_y1, global_x2, global_y2],
                    'class_id': class_id
                })
    return ground_truth

def draw_dashed_rectangle(draw, box, color, width=4, dash_length=12):
    x1, y1, x2, y2 = box
    # Draw segments for top line
    for x in range(int(x1), int(x2), dash_length * 2):
        draw.line([(x, y1), (min(x + dash_length, x2), y1)], fill=color, width=width)
    # Draw segments for bottom line
    for x in range(int(x1), int(x2), dash_length * 2):
        draw.line([(x, y2), (min(x + dash_length, x2), y2)], fill=color, width=width)
    # Draw segments for left line
    for y in range(int(y1), int(y2), dash_length * 2):
        draw.line([(x1, y), (x1, min(y + dash_length, y2))], fill=color, width=width)
    # Draw segments for right line
    for y in range(int(y1), int(y2), dash_length * 2):
        draw.line([(x2, y), (x2, min(y + dash_length, y2))], fill=color, width=width)

def generate_error_map(map_id, tif_name, model):
    tif_path = os.path.join(BASE_DIR, "data", "raw_charts", tif_name)
    output_path = os.path.join(OUTPUT_DIR, f"{map_id}_errors.jpg")
    
    print(f"\nProcessing Errors for Map {map_id}...")
    
    # 1. Predictions
    predictions = run_sliding_window_predict(tif_path, model, conf_threshold=0.25)
    
    # 2. Ground Truths
    ground_truths = load_ground_truth(map_id)
    
    # 3. Perform IoU Matching (Assign unique IDs)
    for i, gt in enumerate(ground_truths):
        gt['id'] = f"gt_{i}"
    for i, pred in enumerate(predictions):
        pred['id'] = f"pred_{i}"
        
    matched_gt_ids = set()
    matched_pred_ids = set()
    
    for cls in range(6):
        gts_in_cls = [gt for gt in ground_truths if gt['class_id'] == cls]
        preds_in_cls = [pred for pred in predictions if pred['class_id'] == cls]
        preds_in_cls = sorted(preds_in_cls, key=lambda x: x['conf'], reverse=True)
        
        for pred in preds_in_cls:
            best_iou = 0.0
            best_gt = None
            for gt in gts_in_cls:
                if gt['id'] in matched_gt_ids:
                    continue
                iou = calculate_iou(pred['box'], gt['box'])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt
                    
            if best_iou >= 0.3 and best_gt is not None:
                matched_gt_ids.add(best_gt['id'])
                matched_pred_ids.add(pred['id'])
                
    matches = [pred for pred in predictions if pred['id'] in matched_pred_ids]
    false_positives = [pred for pred in predictions if pred['id'] not in matched_pred_ids]
    misses = [gt for gt in ground_truths if gt['id'] not in matched_gt_ids]
    
    print(f"Matches (TP): {len(matches)} | Misses (FN): {len(misses)} | False Alarms (FP): {len(false_positives)}")
    
    # 4. Open original image
    img = Image.open(tif_path)
    img.seek(0)
    if img.mode != 'RGB':
        img = img.convert('RGB')
        
    draw = ImageDraw.Draw(img)
    
    # Draw Misses (dashed line in class color)
    for fn in misses:
        cls_id = fn['class_id']
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        draw_dashed_rectangle(draw, fn['box'], color, width=4)
        
    # Draw False Alarms (solid line in class color)
    for fp in false_positives:
        cls_id = fp['class_id']
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        draw.rectangle(fp['box'], outline=color, width=4)
        
    # Draw Legend Card in top-left
    legend_w = 420
    legend_h = 280
    draw.rectangle([10, 10, 10 + legend_w, 10 + legend_h], fill=(45, 45, 45))
    draw.rectangle([10, 10, 10 + legend_w, 10 + legend_h], outline=(255, 255, 255), width=2)
    
    # Font selection
    try:
        font_title = ImageFont.truetype("arial.ttf", 20)
        font_body = ImageFont.truetype("arial.ttf", 15)
        font_legend = ImageFont.truetype("arial.ttf", 13)
    except IOError:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()
        font_legend = ImageFont.load_default()
        
    draw.text((25, 20), f"Map {map_id} - Diagnostic Key", fill=(255, 255, 255), font=font_title)
    
    # Line styles key (Only FN and FP)
    draw_dashed_rectangle(draw, [25, 55, 55, 65], (255, 255, 255), width=2, dash_length=4)
    draw.text((70, 52), "Dashed Line: Missed Hazard (FN)", fill=(255, 255, 255), font=font_body)
    
    draw.rectangle([25, 80, 55, 90], outline=(255, 255, 255), width=3)
    draw.text((70, 77), "Thick Line: False Alarm (FP)", fill=(255, 255, 255), font=font_body)
    
    # Class colors key
    draw.text((25, 105), "Class Colors:", fill=(200, 200, 200), font=font_body)
    
    y_offset = 130
    for cid, cname in CLASSES.items():
        color = CLASS_COLORS[cid]
        # Draw a solid color block
        draw.rectangle([25, y_offset, 45, y_offset + 15], fill=color)
        draw.text((60, y_offset - 2), cname, fill=(255, 255, 255), font=font_legend)
        y_offset += 25
        
    # Save Image
    img.save(output_path, format="JPEG", quality=80)
    print(f"Saved diagnostic map to: {output_path}")

def main():
    model = YOLO(MODEL_PATH)
    maps = [
        ("2403-0", "2403-0.tif"),
        ("2293-0", "2293-0.tif"),
        ("3833-0", "3833-0.tif"),
        ("1610-0", "1610-0.tif")
    ]
    
    for mid, tif in maps:
        generate_error_map(mid, tif, model)
    print("\nAll 4 error diagnostic JPEGs have been pre-rendered successfully!")

if __name__ == '__main__':
    main()
