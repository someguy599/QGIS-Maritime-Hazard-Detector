import os
import cv2
import numpy as np

# Class mappings
CLASSES = {
    0: "rock_covers_uncovers",
    1: "wreck",
    2: "obstruction",
    3: "mast",
    4: "underwater_rock",
    5: "wreck_awash"
}

def calculate_iou(box1, box2):
    """
    Computes Intersection over Union (IoU) between two boxes [x1, y1, x2, y2].
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    x1_i = max(x1_1, x1_2)
    y1_i = max(y1_1, y1_2)
    x2_i = min(x2_1, x2_2)
    y2_i = min(y2_1, y2_2)
    
    if x2_i <= x1_i or y2_i <= y1_i:
        return 0.0
        
    intersection_area = (x2_i - x1_i) * (y2_i - y1_i)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = area1 + area2 - intersection_area
    
    return intersection_area / union_area

def global_nms(detections, iou_threshold=0.45):
    """
    Performs Non-Maximum Suppression on georeferenced bounding boxes.
    detections: list of dicts: {'box': [x1, y1, x2, y2], 'conf': score, 'class_id': id, 'geo_point': (x_geo, y_geo)}
    """
    if not detections:
        return []
        
    detections = sorted(detections, key=lambda x: x['conf'], reverse=True)
    keep = []
    
    while len(detections) > 0:
        best = detections.pop(0)
        keep.append(best)
        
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

def detect_hazards_in_raster(
    image_path, 
    model_path, 
    x_origin, 
    y_origin, 
    pixel_width, 
    pixel_height, 
    conf_threshold=0.25, 
    iou_threshold=0.45, 
    tile_size=640, 
    overlap=100
):
    """
    Slices the large TIFF image, runs ONNX inference, projects detections to
    geographic coordinate reference system, and merges duplicates via NMS.
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Raster file not found: {image_path}")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"ONNX model file not found: {model_path}")
        
    # 1. Load ONNX model using OpenCV DNN
    net = cv2.dnn.readNetFromONNX(model_path)
    
    # 2. Open full-resolution image using OpenCV
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"OpenCV could not load image: {image_path}")
        
    orig_h, orig_w, _ = img.shape
    stride = tile_size - overlap
    
    global_detections = []
    
    # 3. Sliding window over the image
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
            tile = img[y_start:y_end, x_start:x_end]
            
            # Prepare blob (YOLO expectations: float32, RGB order, shape 1x3x640x640)
            blob = cv2.dnn.blobFromImage(tile, 1.0 / 255.0, (640, 640), swapRB=True, crop=False)
            net.setInput(blob)
            
            # Forward pass
            outputs = net.forward()
            predictions = outputs[0].T
            
            # Rescale scale factors from 640x640 to local tile dimensions
            tile_h, tile_w, _ = tile.shape
            x_scale = tile_w / 640.0
            y_scale = tile_h / 640.0
            
            for pred in predictions:
                scores = pred[4:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > conf_threshold:
                    x_center_tile, y_center_tile, w_tile, h_tile = pred[0:4]
                    
                    # Convert to pixel coordinates relative to the tile
                    x_tile = (x_center_tile - w_tile / 2.0) * x_scale
                    y_tile = (y_center_tile - h_tile / 2.0) * y_scale
                    w_pixel = w_tile * x_scale
                    h_pixel = h_tile * y_scale
                    
                    # Convert to global pixel coordinates on the full map
                    global_x1 = x_start + x_tile
                    global_y1 = y_start + y_tile
                    global_x2 = global_x1 + w_pixel
                    global_y2 = global_y1 + h_pixel
                    
                    # Compute spatial georeferenced coordinates
                    # Center of the bounding box on the full map in pixels
                    center_x_pixel = global_x1 + w_pixel / 2.0
                    center_y_pixel = global_y1 + h_pixel / 2.0
                    
                    # Affine transformation to map coordinates
                    x_geo = x_origin + center_x_pixel * pixel_width
                    y_geo = y_origin - center_y_pixel * pixel_height  # Y is inverted in screen vs map space
                    
                    # Map coordinates of bounding box corners
                    geo_x1 = x_origin + global_x1 * pixel_width
                    geo_y1 = y_origin - global_y1 * pixel_height
                    geo_x2 = x_origin + global_x2 * pixel_width
                    geo_y2 = y_origin - global_y2 * pixel_height
                    
                    global_detections.append({
                        'box': [global_x1, global_y1, global_x2, global_y2],
                        'geo_box': [geo_x1, geo_y1, geo_x2, geo_y2],
                        'geo_point': (x_geo, y_geo),
                        'conf': float(confidence),
                        'class_id': int(class_id)
                    })
                    
            if x_end == orig_w:
                break
            x += stride
            
        if y_end == orig_h:
            break
        y += stride
        
    # 4. Merge duplicate boundary boxes using NMS
    merged_detections = global_nms(global_detections, iou_threshold=iou_threshold)
    
    # Base severities matching our approved plan
    BASE_SEVERITIES = {
        0: 40,  # rock_covers_uncovers
        1: 20,  # wreck
        2: 20,  # obstruction
        3: 35,  # mast (35 points as our approved balance)
        4: 50,  # underwater_rock
        5: 50   # wreck_awash
    }
    
    # 5. Format results to return to the QGIS layer populator
    results = []
    for det in merged_detections:
        # Calculate center pixel coordinates for this detection
        x1_p, y1_p, x2_p, y2_p = det['box']
        cx_p = (x1_p + x2_p) / 2.0
        cy_p = (y1_p + y2_p) / 2.0
        
        # Calculate cluster density (count neighbors within 300 pixels)
        neighbors = 0
        for other in merged_detections:
            if other == det:
                continue
            ox1_p, oy1_p, ox2_p, oy2_p = other['box']
            ocx_p = (ox1_p + ox2_p) / 2.0
            ocy_p = (oy1_p + oy2_p) / 2.0
            dist = np.sqrt((cx_p - ocx_p)**2 + (cy_p - ocy_p)**2)
            if dist <= 300:
                neighbors += 1
                
        base_sev = BASE_SEVERITIES.get(det['class_id'], 20)
        density_penalty = min(50, neighbors * 10)
        risk_score = base_sev + density_penalty
        
        results.append({
            'class_id': det['class_id'],
            'class_name': CLASSES.get(det['class_id'], 'unknown'),
            'confidence': det['conf'],
            'x_geo': det['geo_point'][0],
            'y_geo': det['geo_point'][1],
            'geo_box': det['geo_box'], # [x1, y1, x2, y2] in map coordinates
            'base_sev': base_sev,
            'risk_score': risk_score
        })
        
    return results
