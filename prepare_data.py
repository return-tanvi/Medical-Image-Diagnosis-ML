import os
import shutil
import random
import glob

# Paths
PNEU_DIR = r"C:\Users\tanvi\Downloads\archive (1)\chest_xray"
TUMOR_DIR = r"C:\Users\tanvi\Downloads\archive (2)"
TARGET_DIR = r"c:\Users\tanvi\OneDrive\Desktop\3.2\ml-project\data"

TRAIN_SPLIT = 0.8  # 80% train, 20% validation
random.seed(42)

def make_dirs():
    for split in ['train', 'val']:
        for cls in ['Normal', 'Pneumonia', 'Tumor']:
            path = os.path.join(TARGET_DIR, split, cls)
            os.makedirs(path, exist_ok=True)
            # Clear existing files if any
            for f in glob.glob(os.path.join(path, "*.*")):
                try: os.remove(f)
                except: pass

def collect_files():
    files = {
        'Normal': [],
        'Pneumonia': [],
        'Tumor': []
    }
    
    # 1. Collect Normal and Pneumonia from Chest X-Ray
    for split in ['train', 'test', 'val']:
        base = os.path.join(PNEU_DIR, split)
        if os.path.exists(base):
            # Normal
            norm_dir = os.path.join(base, "NORMAL")
            if os.path.exists(norm_dir):
                files['Normal'].extend(glob.glob(os.path.join(norm_dir, "*.*")))
            
            # Pneumonia
            pneu_dir = os.path.join(base, "PNEUMONIA")
            if os.path.exists(pneu_dir):
                files['Pneumonia'].extend(glob.glob(os.path.join(pneu_dir, "*.*")))
                
    # 2. Collect Tumor from Brain MRI
    # Tumor = 'yes'
    yes_dir = os.path.join(TUMOR_DIR, "yes")
    if os.path.exists(yes_dir):
        files['Tumor'].extend(glob.glob(os.path.join(yes_dir, "*.*")))
        
    # 'no' -> add to Normal to balance and provide MRI negatives
    no_dir = os.path.join(TUMOR_DIR, "no")
    if os.path.exists(no_dir):
        files['Normal'].extend(glob.glob(os.path.join(no_dir, "*.*")))
        
    return files

def copy_files(files_dict):
    for cls, flist in files_dict.items():
        # filter out text files/unwanted
        valid_files = [f for f in flist if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        random.shuffle(valid_files)
        
        # Limit total files so training is reasonably fast but good enough
        # We'll take max 1000 per class so training doesn't take hours right now
        MAX_FILES = 1000
        if len(valid_files) > MAX_FILES:
            valid_files = valid_files[:MAX_FILES]
            
        split_idx = int(len(valid_files) * TRAIN_SPLIT)
        train_list = valid_files[:split_idx]
        val_list = valid_files[split_idx:]
        
        print(f"Copying {cls}: {len(train_list)} train, {len(val_list)} val")
        
        for i, src in enumerate(train_list):
            ext = os.path.splitext(src)[1]
            dest = os.path.join(TARGET_DIR, 'train', cls, f"{cls}_train_{i}{ext}")
            shutil.copy2(src, dest)
            
        for i, src in enumerate(val_list):
            ext = os.path.splitext(src)[1]
            dest = os.path.join(TARGET_DIR, 'val', cls, f"{cls}_val_{i}{ext}")
            shutil.copy2(src, dest)

if __name__ == "__main__":
    print("Preparing directories...")
    make_dirs()
    print("Collecting files...")
    all_files = collect_files()
    for k, v in all_files.items():
        print(f"Found {len(v)} raw files for {k}")
    print("Copying and splitting files (max 1000/class for speed)...")
    copy_files(all_files)
    print("DONE!")
