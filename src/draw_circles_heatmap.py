import os
import sys
import glob
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Add root folder to python path
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# Paths configuration
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUTPUT_DIR = os.path.join(BASE_DIR, "comparison_results")
TILES_DIR = os.path.join(BASE_DIR, "data", "tiles")

os.makedirs(OUTPUT_DIR, exist_ok=True)

CLASSES = {
    0: "rock_covers_uncovers",
    1: "wreck",
    2: "obstruction",
    3: "mast",
    4: "underwater_rock",
    5: "wreck_awash"
}

# Severity weights matching our plan
BASE_SEVERITIES = {
    0: 40,  # rock_covers_uncovers
    1: 20,  # wreck
    2: 20,  # obstruction
    3: 35,  # mast
    4: 50,  # underwater_rock
    5: 50   # wreck_awash
}

# RGB colors for drawing classes
CLASS_COLORS = {
    0: (239, 68, 68),    # Red
    1: (59, 130, 246),   # Blue
    2: (217, 70, 239),   # Magenta
    3: (16, 185, 129),   # Green
    4: (251, 191, 36),   # Yellow
    5: (6, 182, 212)     # Cyan
}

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

def main():
    map_id = "2403-0"
    tif_name = "2403-0.tif"
    raw_charts_dir = os.path.join(BASE_DIR, "data", "raw_charts")
    tif_path = os.path.join(raw_charts_dir, tif_name)
    output_path = os.path.join(OUTPUT_DIR, f"{map_id}_heatmap.jpg")
    
    print("Loading Ground Truth hazard annotations...")
    predictions = load_ground_truth(map_id)
    print(f"Loaded {len(predictions)} manual hazards for map {map_id}.")
    
    # 1. Open original image
    img = Image.open(tif_path)
    img.seek(0)
    orig_w, orig_h = img.size
    
    if img.mode != 'RGB':
        img = img.convert('RGB')
        
    # 2. Create blank transparent overlay layer
    rgba_overlay = Image.new("RGBA", (orig_w, orig_h), (0, 0, 0, 0))
    
    circle_radius = 120  # Smaller circles (tightly bounded)
    circle_size = circle_radius * 2
    
    print("Drawing dynamic-opacity overlapping circles...")
    for pred in predictions:
        x1, y1, x2, y2 = pred['box']
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        
        base_sev = BASE_SEVERITIES.get(pred['class_id'], 20)
        
        # Calculate cluster density (count neighbors within 300 pixels)
        neighbors = 0
        for other in predictions:
            if other == pred:
                continue
            ox1, oy1, ox2, oy2 = other['box']
            ocx = (ox1 + ox2) / 2.0
            ocy = (oy1 + oy2) / 2.0
            dist = np.sqrt((cx - ocx)**2 + (cy - ocy)**2)
            if dist <= 300:
                neighbors += 1
                
        density_penalty = min(50, neighbors * 10)
        total_risk = base_sev + density_penalty
        
        # Map base severity (20 to 50) to transparency alpha (24 to 60 out of 255)
        # This keeps the drawing opacity purely class-based, while the numerical total_risk is still computed.
        alpha_val = int(base_sev * 1.2)
        
        # Generate custom alpha mask for this circle
        circle_mask = Image.new("L", (circle_size, circle_size), 0)
        mask_draw = ImageDraw.Draw(circle_mask)
        mask_draw.ellipse([0, 0, circle_size, circle_size], fill=alpha_val)
        
        # Calculate paste position
        paste_x = int(cx - circle_radius)
        paste_y = int(cy - circle_radius)
        
        # Use a single uniform Orange color for all risk circles
        uniform_color = (255, 120, 0)
        
        # Paste solid orange color into the overlay using the dynamic mask
        rgba_overlay.paste(uniform_color, (paste_x, paste_y, paste_x + circle_size, paste_y + circle_size), mask=circle_mask)
        
    # 3. Blend transparent overlay layer over original image
    print("Blending overlay onto the chart...")
    blended = Image.alpha_composite(img.convert('RGBA'), rgba_overlay)
    blended = blended.convert('RGB')
    
    # 4. Draw predicted hazard bounding boxes in class colors
    draw_boxes = ImageDraw.Draw(blended)
    for pred in predictions:
        cls_id = pred['class_id']
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        draw_boxes.rectangle(pred['box'], outline=color, width=2)
        
    # 5. Draw Legend Card
    draw_legend = ImageDraw.Draw(blended)
    legend_w = 400
    legend_h = 140
    draw_legend.rectangle([10, 10, 10 + legend_w, 10 + legend_h], fill=(45, 45, 45))
    draw_legend.rectangle([10, 10, 10 + legend_w, 10 + legend_h], outline=(255, 255, 255), width=2)
    
    try:
        font_title = ImageFont.truetype("arial.ttf", 18)
        font_body = ImageFont.truetype("arial.ttf", 14)
    except IOError:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()
        
    draw_legend.text((25, 20), "Compounded Circle Risk Map Key", fill=(255, 255, 255), font=font_title)
    
    # Explain opacity blending
    draw_legend.rectangle([25, 55, 45, 75], fill=(255, 120, 0, 20)) # Faint orange circle
    draw_legend.text((60, 56), "Low Risk: Faint Orange Circle", fill=(255, 255, 255), font=font_body)
    
    draw_legend.rectangle([25, 90, 45, 110], fill=(255, 120, 0, 100)) # Dark orange circle
    draw_legend.text((60, 96), "Overlapping High Density Cluster", fill=(255, 255, 255), font=font_body)
        
    # Save Image (Overwriting 2403-0_heatmap.jpg directly!)
    blended.save(output_path, format="JPEG", quality=80)
    print(f"Successfully generated and saved risk circles map to: {output_path}")

if __name__ == '__main__':
    main()
