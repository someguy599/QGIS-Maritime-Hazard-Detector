import sys
import os
from PIL import Image
import numpy as np

def inspect_image(filepath):
    try:
        print(f"Opening {filepath}...")
        img = Image.open(filepath)
        print("--- General Information ---")
        print(f"Format: {img.format}")
        print(f"Size: {img.width} x {img.height} pixels (Width x Height)")
        print(f"Mode: {img.mode}")
        
        # Check for multiple pages/layers (TIFF can contain multiple frames)
        n_frames = getattr(img, "n_frames", 1)
        print(f"Number of frames/layers: {n_frames}")
        
        # Display tags if available
        print("\n--- TIFF Metadata Tags ---")
        if img.tag_v2:
            # tag_v2 provides named/parsed tags in Pillow
            for tag, value in img.tag_v2.items():
                # Format tag name
                tag_name = tag
                val_str = str(value)
                if len(val_str) > 150:
                    val_str = val_str[:150] + "... (truncated)"
                print(f"Tag {tag_name}: {val_str}")
        elif img.tag:
            for tag_id, value in img.tag.items():
                val_str = str(value)
                if len(val_str) > 150:
                    val_str = val_str[:150] + "... (truncated)"
                print(f"Tag {tag_id}: {val_str}")
        else:
            print("No tags found.")
            
    except Exception as e:
        print(f"Error inspecting image: {e}", file=sys.stderr)

if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/raw_charts/2403-0.tif"))
    inspect_image(target)
