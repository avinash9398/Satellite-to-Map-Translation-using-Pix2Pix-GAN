import os
import cv2
import numpy as np
import random
from PIL import Image

def generate_pair(width=256, height=256):
    """
    Generates a single synthetic pair:
    1. Input: Range & Intensity image (RGB composite)
       - Red: LiDAR/SAR backscatter intensity (materials)
       - Green: LiDAR Range/Elevation (height of structures)
       - Blue: Textural background noise
    2. Target: Simplified 2D map
       - Background: White (255, 255, 255)
       - Roads: Dark Grey (80, 80, 80)
       - Buildings: Soft Red (239, 68, 68)
    """
    # -------------------------------------------------------------
    # 1. Initialize Canvas
    # -------------------------------------------------------------
    # Map target: initialized to white
    map_img = np.ones((height, width, 3), dtype=np.uint8) * 255
    
    # Satellite Range & Intensity: initialized to flat terrain with noise
    sat_intensity = np.random.randint(40, 80, (height, width), dtype=np.uint8) # Red: Grass intensity
    sat_range = np.random.randint(5, 20, (height, width), dtype=np.uint8)       # Green: Terrain height
    sat_noise = np.random.randint(30, 90, (height, width), dtype=np.uint8)     # Blue: Terrain texture
    
    # Combine into satellite composite
    sat_img = cv2.merge([sat_intensity, sat_range, sat_noise])

    # -------------------------------------------------------------
    # 2. Draw Roads (Simplified grid with curves)
    # -------------------------------------------------------------
    num_roads = random.randint(2, 4)
    roads_mask = np.zeros((height, width), dtype=np.uint8)
    
    for _ in range(num_roads):
        is_horizontal = random.choice([True, False])
        thickness = random.randint(6, 12)
        
        if is_horizontal:
            # Horizontal-ish road with a slight sine wave curve
            y_base = random.randint(30, height - 30)
            pts = []
            for x in range(0, width, 10):
                y = int(y_base + 15 * np.sin(x / 40.0))
                y = max(0, min(height - 1, y))
                pts.append((x, y))
            pts = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.polylines(roads_mask, [pts], isClosed=False, color=255, thickness=thickness)
        else:
            # Vertical-ish road with a curve
            x_base = random.randint(30, width - 30)
            pts = []
            for y in range(0, height, 10):
                x = int(x_base + 15 * np.sin(y / 40.0))
                x = max(0, min(width - 1, x))
                pts.append((x, y))
            pts = np.array(pts, np.int32).reshape((-1, 1, 2))
            cv2.polylines(roads_mask, [pts], isClosed=False, color=255, thickness=thickness)

    # Apply roads to Map image: Grey roads
    map_img[roads_mask > 0] = [80, 80, 80]
    
    # Apply roads to Satellite Range & Intensity image
    # - Roads are asphalt: low/flat height (15 on Green)
    # - Roads have medium-low backscatter intensity (90 on Red)
    # - Low noise (40 on Blue)
    sat_img[roads_mask > 0] = [90, 15, 40]

    # -------------------------------------------------------------
    # 3. Draw Buildings (Rectangles avoiding roads if possible)
    # -------------------------------------------------------------
    num_buildings = random.randint(8, 16)
    for _ in range(num_buildings):
        b_w = random.randint(15, 35)
        b_h = random.randint(15, 35)
        x_min = random.randint(5, width - b_w - 5)
        y_min = random.randint(5, height - b_h - 5)
        
        # Check if building overlaps too heavily with roads
        patch = roads_mask[y_min:y_min+b_h, x_min:x_min+b_w]
        if np.mean(patch) > 100: # Skip building if it overlaps > 40% with a road
            continue
            
        # Draw building on map: Soft Red [R=239, G=68, B=68] (Note OpenCV is BGR: B=68, G=68, R=239)
        cv2.rectangle(map_img, (x_min, y_min), (x_min + b_w, y_min + b_h), (68, 68, 239), -1)
        
        # Draw building on Range-Intensity image
        # - High elevation: Green channel ranges from 180 to 255 (simulates tall structure)
        # - Metal/concrete reflection: Red channel is high (200 to 255)
        # - Random color details on Blue (100 to 180)
        building_height = random.randint(180, 255)
        building_intensity = random.randint(200, 255)
        building_texture = random.randint(100, 180)
        
        cv2.rectangle(sat_img, (x_min, y_min), (x_min + b_w, y_min + b_h), 
                      (building_intensity, building_height, building_texture), -1)
        
        # Add a subtle "shadow" to the range-intensity image to simulate LiDAR scanning or lighting
        # offset shadow to bottom-right
        shadow_offset_x = 2
        shadow_offset_y = 2
        cv2.rectangle(sat_img, (x_min + b_w, y_min + shadow_offset_y), 
                      (x_min + b_w + shadow_offset_x, y_min + b_h + shadow_offset_y), 
                      (50, 10, 30), -1) # Dark shadow
        cv2.rectangle(sat_img, (x_min + shadow_offset_x, y_min + b_h), 
                      (x_min + b_w + shadow_offset_x, y_min + b_h + shadow_offset_y), 
                      (50, 10, 30), -1) # Dark shadow

    return sat_img, map_img

def build_dataset(base_dir="data", num_train=100, num_val=15):
    """
    Creates training and validation folders and populates them.
    """
    print(f"Generating synthetic dataset inside directory '{base_dir}'...")
    for split in ["train", "val"]:
        sat_path = os.path.join(base_dir, split, "satellite")
        map_path = os.path.join(base_dir, split, "map")
        os.makedirs(sat_path, exist_ok=True)
        os.makedirs(map_path, exist_ok=True)
        
        num_samples = num_train if split == "train" else num_val
        for i in range(num_samples):
            sat, map_val = generate_pair()
            # Save files
            cv2.imwrite(os.path.join(sat_path, f"img_{i}.png"), sat)
            cv2.imwrite(os.path.join(map_path, f"img_{i}.png"), map_val)
            
    print("Dataset generation complete!")

if __name__ == "__main__":
    import sys
    # Allow overriding output folder
    out_dir = "data"
    if len(sys.argv) > 1:
        out_dir = sys.argv[1]
    build_dataset(base_dir=out_dir)
