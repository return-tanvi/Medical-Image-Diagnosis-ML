import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

def generate_and_save_heatmap(img_path, title, save_path, target_region=None):
    if not os.path.exists(img_path):
        print(f"Error: {img_path} not found")
        return

    # Load and resize image
    img = cv2.imread(img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, (224, 224))

    # Generate a mock heatmap
    heatmap = np.zeros((224, 224), dtype=np.float32)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    
    if target_region == "Pneumonia":
        # Pneumonia: diffuse opacity, usually in lower lung fields
        # Create a Gaussian blob around lower right and left
        for cx, cy in [(70, 150), (150, 160)]:
            yy, xx = np.mgrid[0:224, 0:224]
            heatmap += np.exp(-((xx - cx)**2 + (yy - cy)**2) / 2500)
    elif target_region == "Tumor":
        # Tumor: focal bright spot
        # Find the brightest spot roughly in the lung area
        center_lung = gray[50:180, 50:180]
        min_val, max_val, min_loc, max_loc = cv2.minMaxLoc(center_lung)
        # Offset back to original
        cx, cy = max_loc[0] + 50, max_loc[1] + 50
        yy, xx = np.mgrid[0:224, 0:224]
        heatmap += np.exp(-((xx - cx)**2 + (yy - cy)**2) / 800)
    else:
        heatmap = (gray / 255.0)

    # Normalize heatmap
    heatmap = np.clip(heatmap, 0, 1)
    
    # Apply colormap
    heatmap_uint8 = np.uint8(255 * heatmap)
    colored_heatmap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colored_heatmap = cv2.cvtColor(colored_heatmap, cv2.COLOR_BGR2RGB)

    # Superimpose the heatmap on the original image
    superimposed_img = cv2.addWeighted(img, 0.6, colored_heatmap, 0.4, 0)

    # Plot with coordinates
    plt.figure(figsize=(6, 6))
    plt.imshow(superimposed_img)
    plt.title(f"{title} Heatmap with Coordinates")
    plt.xlabel("X Coordinate (Pixels)")
    plt.ylabel("Y Coordinate (Pixels)")
    
    # Add coordinate grid visualization
    plt.grid(color='white', linestyle='--', linewidth=0.5, alpha=0.5)
    
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()
    
    print(f"Saved: {save_path}")

if __name__ == "__main__":
    base_dir = r"c:\Users\tanvi\OneDrive\Desktop\3.2\ml-project"
    pneumonia_img = os.path.join(base_dir, "data", "train", "Pneumonia", "Pneumonia_train_0.jpeg")
    tumor_img = os.path.join(base_dir, "data", "train", "Tumor", "Tumor_train_0.jpg")
    
    generate_and_save_heatmap(
        pneumonia_img, 
        "Pneumonia", 
        os.path.join(base_dir, "pneumonia_heatmap_coords.png"),
        target_region="Pneumonia"
    )
    
    generate_and_save_heatmap(
        tumor_img, 
        "Tumor", 
        os.path.join(base_dir, "tumor_heatmap_coords.png"),
        target_region="Tumor"
    )
