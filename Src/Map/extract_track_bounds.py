import numpy as np
import csv
import math
import yaml
import os
from PIL import Image

def find_file(filename):
    """Automatically searches all folders to find the exact path of a file."""
    for root, dirs, files in os.walk("."):
        if filename in files:
            return os.path.join(root, filename)
    return None

def read_yaml(yaml_path):
    """Reads the YAML file to get map resolution and origin."""
    with open(yaml_path, 'r') as f:
        data = yaml.safe_load(f)
    return data['resolution'], data['origin']

def world_to_pixel(x, y, resolution, origin, img_height):
    """Converts x,y coordinates in meters to map pixels."""
    px = int((x - origin[0]) / resolution)
    py = img_height - 1 - int((y - origin[1]) / resolution)
    return px, py

def cast_ray(x, y, angle, map_array, resolution, origin, img_height, img_width):
    """Casts a virtual ray and measures distance to the wall."""
    step_size = 0.05  # Resolution of the ray in meters
    max_distance = 15.0  # Give up if no wall is found within 15 meters
    
    distance = 0.0
    while distance < max_distance:
        current_x = x + distance * math.cos(angle)
        current_y = y + distance * math.sin(angle)
        
        px, py = world_to_pixel(current_x, current_y, resolution, origin, img_height)
        
        # Check if ray went out of map bounds
        if px < 0 or px >= img_width or py < 0 or py >= img_height:
            break
            
        # If a black/gray pixel is found (pixel value < 200), we hit a wall
        pixel_value = map_array[py, px]
        if pixel_value < 200: 
            break
            
        distance += step_size
        
    return distance

def main():
    print("🔍 Searching for files automatically...")
    
    # KENDİ DOSYASINI KENDİ BULAN SİSTEM
    map_yaml = find_file("Spa_map.yaml")
    map_png = find_file("Spa_map.png")
    csv_path = find_file("referans_cizgi.csv")

    if not map_yaml:
        print("❌ ERROR: 'Spa_map.yaml' not found in any folder!") 
        return
    if not map_png:
        print("❌ ERROR: 'Spa_map.png' not found in any folder!") 
        return
    if not csv_path:
        print("❌ ERROR: 'referans_cizgi.csv' not found in any folder!") 
        return

    print(f"✅ Found YAML: {map_yaml}")
    print(f"✅ Found PNG:  {map_png}")
    print(f"✅ Found CSV:  {csv_path}")

    # track_bounds.csv dosyasını bulduğu referans çizgisinin yanına kaydet
    output_csv = os.path.join(os.path.dirname(csv_path), "track_bounds.csv")

    print("\nLoading map and YAML files...")
    resolution, origin = read_yaml(map_yaml)
    img = Image.open(map_png).convert('L') # Convert to Grayscale
    img_width, img_height = img.size
    map_array = np.array(img)
    
    print("Loading reference line...")
    waypoints = []
    with open(csv_path, 'r') as f:
        reader = csv.reader(f)
        next(reader) # Skip the header
        for row in reader:
            if row:
                waypoints.append([float(row[0]), float(row[1])])
                
    results = []
    print("Firing rays! Calculating track boundaries (This may take 10-15 seconds)...")
    
    for i in range(len(waypoints)):
        x, y = waypoints[i]
        
        # Look at the next point to calculate heading direction
        if i < len(waypoints) - 1:
            next_x, next_y = waypoints[i+1]
        else:
            next_x, next_y = x + (x - waypoints[i-1][0]), y + (y - waypoints[i-1][1])
            
        forward_angle = math.atan2(next_y - y, next_x - x)
        
        # Look Left (+90 degrees) and Right (-90 degrees)
        left_angle = forward_angle + (math.pi / 2.0)
        right_angle = forward_angle - (math.pi / 2.0)
        
        left_distance = cast_ray(x, y, left_angle, map_array, resolution, origin, img_height, img_width)
        right_distance = cast_ray(x, y, right_angle, map_array, resolution, origin, img_height, img_width)
        
        results.append([x, y, right_distance, left_distance])
        
    # Save the calculated boundaries
    with open(output_csv, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['x_m', 'y_m', 'w_tr_right_m', 'w_tr_left_m'])
        writer.writerows(results)
        
    print(f"✅ SUCCESS! Track boundaries saved to '{output_csv}'.")

if __name__ == '__main__':
    main()