import os
import numpy as np
import xml.etree.ElementTree as ET

# --- CONFIGURATION ---
JAAD_PATH = "JAAD" 
ANNOTATIONS_DIR = os.path.join(JAAD_PATH, "annotations")
SEQ_LEN = 32  # <--- CHANGED FROM 16 TO 32 (1.0 Second Context)

def extract_jaad_features():
    print(f"Looking for annotations in: {ANNOTATIONS_DIR}")
    print(f"Extraction Mode: {SEQ_LEN} frames history")
    
    if not os.path.exists(ANNOTATIONS_DIR):
        print("ERROR: Annotation folder not found!")
        return

    X_data = [] 
    y_data = [] 
    
    files = [f for f in os.listdir(ANNOTATIONS_DIR) if f.endswith('.xml')]
    print(f"Found {len(files)} XML files. Processing...")

    for filename in files:
        tree = ET.parse(os.path.join(ANNOTATIONS_DIR, filename))
        root = tree.getroot()
        
        width = 1920.0
        height = 1080.0
        
        for track in root.findall('track'):
            if track.attrib['label'] != 'pedestrian': continue
            
            # --- INTENT LOGIC ---
            is_crosser = 0
            for box in track.findall('box'):
                for att in box.findall('attribute'):
                    if att.attrib['name'] == 'cross' and att.text == 'crossing':
                        is_crosser = 1
                        break
                if is_crosser == 1: break
            
            # --- TRAJECTORY ---
            boxes = track.findall('box')
            boxes.sort(key=lambda x: int(x.attrib['frame'])) 
            
            traj_data = []
            for box in boxes:
                x1 = float(box.attrib['xtl'])
                y1 = float(box.attrib['ytl'])
                x2 = float(box.attrib['xbr'])
                y2 = float(box.attrib['ybr'])
                
                w = (x2 - x1) / width
                h = (y2 - y1) / height
                cx = (x1 + (x2-x1)/2) / width
                cy = (y1 + (y2-y1)/2) / height
                
                traj_data.append([cx, cy, w, h])
            
            # Extract sliding windows of 32 frames
            if len(traj_data) > SEQ_LEN:
                for i in range(len(traj_data) - SEQ_LEN):
                    X_data.append(traj_data[i : i+SEQ_LEN])
                    y_data.append(is_crosser)

    # Convert to Numpy
    X = np.array(X_data, dtype=np.float32)
    y = np.array(y_data, dtype=np.float32)
    
    # --- BALANCING LOGIC ---
    if len(X) > 0:
        print("Balancing Dataset...")
        cross_idx = np.where(y == 1)[0]
        wait_idx = np.where(y == 0)[0]
        
        min_samples = min(len(cross_idx), len(wait_idx))
        
        cross_idx = np.random.choice(cross_idx, min_samples, replace=False)
        wait_idx = np.random.choice(wait_idx, min_samples, replace=False)
        
        final_idx = np.concatenate([cross_idx, wait_idx])
        np.random.shuffle(final_idx)
        
        X = X[final_idx]
        y = y[final_idx]

        print("------------------------------------------------")
        print(f"BALANCED DATASET (32-Frame): {len(X)} total sequences.")
        print(f"  > Crossing: {np.sum(y==1)}")
        print(f"  > Waiting:  {np.sum(y==0)}")
        print("------------------------------------------------")
        np.save('X_train.npy', X)
        np.save('y_train.npy', y)
    else:
        print("ERROR: Found 0 pedestrians.")

if __name__ == "__main__":
    extract_jaad_features()