import os
import glob
import re
from PIL import Image, ImageDraw, ImageFont

# Class mappings and standard colors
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

def draw_ground_truth(image_path, tiles_dir, output_path):
    if not os.path.exists(image_path):
        print(f"Error: Map image not found at {image_path}")
        return
    if not os.path.exists(tiles_dir):
        print(f"Error: Tiles directory not found at {tiles_dir}")
        return
        
    print(f"Opening map image: {image_path}...")
    img = Image.open(image_path)
    img.seek(0) # Select frame 0 (full resolution)
    
    orig_w, orig_h = img.size
    print(f"Image dimension: {orig_w} x {orig_h}")
    
    if img.mode != 'RGB':
        img = img.convert('RGB')
        
    annotated_img = img.copy()
    draw = ImageDraw.Draw(annotated_img)
    
    # Determine the tile prefix based on the image base name to match correct annotations
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    if base_name == "2403-0":
        glob_pattern = os.path.join(tiles_dir, "tile_y*_x*.txt")
    else:
        glob_pattern = os.path.join(tiles_dir, f"tile_{base_name}_y*_x*.txt")
        
    label_files = glob.glob(glob_pattern)
    print(f"Found {len(label_files)} annotation files matching pattern: {glob_pattern}. Reconstructing coordinates...")
    
    total_boxes = 0
    for txt_path in label_files:
        filename = os.path.basename(txt_path)
        
        # Parse y_start and x_start from filename (e.g. tile_2293-0_y1620_x3780.txt)
        match = re.search(r'tile_.*y(\d+)_x(\d+)\.txt', filename)
        if not match:
            continue
            
        y_start = int(match.group(1))
        x_start = int(match.group(2))
        
        # Read boxes in file
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    continue
                    
                class_id = int(parts[0])
                x_center_norm = float(parts[1])
                y_center_norm = float(parts[2])
                w_norm = float(parts[3])
                h_norm = float(parts[4])
                
                # Convert normalized coordinates back to 640x640 tile pixel scale
                x_center = x_center_norm * 640.0
                y_center = y_center_norm * 640.0
                w_pixel = w_norm * 640.0
                h_pixel = h_norm * 640.0
                
                # Map tile pixels back to global full image coordinates
                global_x1 = x_start + (x_center - w_pixel / 2.0)
                global_y1 = y_start + (y_center - h_pixel / 2.0)
                global_x2 = x_start + (x_center + w_pixel / 2.0)
                global_y2 = y_start + (y_center + h_pixel / 2.0)
                
                # Draw the bounding box
                color = CLASS_COLORS.get(class_id, (255, 0, 0))
                draw.rectangle([global_x1, global_y1, global_x2, global_y2], outline=color, width=4)
                total_boxes += 1
                
    print(f"Drawn {total_boxes} total hand-labeled boxes.")
    
    # Draw Legend Key Box on the top-left corner
    legend_x = 50
    legend_y = 50
    legend_w = 340
    legend_h = 175
    
    # Solid dark grey background box with a light grey outline
    draw.rectangle([legend_x, legend_y, legend_x + legend_w, legend_y + legend_h], fill=(21, 24, 33), outline=(45, 51, 74), width=3)
    
    try:
        legend_title_font = ImageFont.truetype("Arial.ttf", 20)
        legend_item_font = ImageFont.truetype("Arial.ttf", 16)
    except IOError:
        legend_title_font = ImageFont.load_default()
        legend_item_font = ImageFont.load_default()
        
    # Draw title
    draw.text((legend_x + 15, legend_y + 15), "HAND LABELS (GROUND TRUTH)", fill=(255, 255, 255), font=legend_title_font)
    
    # Draw colored class markers
    for i, (cls_id, cls_name) in enumerate(CLASSES.items()):
        color = CLASS_COLORS[cls_id]
        item_y = legend_y + 55 + i * 25
        
        # Color rectangle indicator
        draw.rectangle([legend_x + 15, item_y, legend_x + 35, item_y + 15], fill=color, outline=(255, 255, 255), width=1)
        # Class label
        draw.text((legend_x + 45, item_y - 2), cls_name.upper(), fill=(255, 255, 255), font=legend_item_font)
        
    print(f"Saving ground truth visualization to: {output_path}...")
    annotated_img.save(output_path)
    print("Reconstruction complete!")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Reconstruct and draw hand annotations on full map.")
    parser.add_argument("--image", default="data/raw_charts/2403-0.tif", help="Input large map image path.")
    parser.add_argument("--tiles_dir", default="data/tiles", help="Directory containing labeled tile texts.")
    parser.add_argument("--output", default="data/ground_truth_map.jpg", help="Path to save annotated output image.")
    args = parser.parse_args()
    
    draw_ground_truth(args.image, args.tiles_dir, args.output)
