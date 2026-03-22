import cv2
import torch
import numpy as np
from ultralytics import YOLO
import torch.nn as nn
import os

# --- TCN CLASS ---
class PedIntentTCN(nn.Module):
    def __init__(self):
        super(PedIntentTCN, self).__init__()
        self.network = nn.Sequential(
            nn.Conv1d(4, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(64),
            nn.Dropout(0.3),
            nn.Conv1d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.BatchNorm1d(128),
            nn.Dropout(0.3),
            nn.Conv1d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1)
        )
        self.fc = nn.Linear(128, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = x.permute(0, 2, 1) 
        features = self.network(x).squeeze(-1)
        return self.sigmoid(self.fc(features))

# --- CONFIG ---
video_path = "Test_Video.mp4" 
model_path = "models/my_tcn_model.pth"

# --- CHECK FILES ---
if not os.path.exists(video_path):
    print(f"ERROR: Video not found at {video_path}")
    exit()

# 1. Load Brain
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = PedIntentTCN().to(device)
try:
    model.load_state_dict(torch.load(model_path, map_location=device))
except:
    print("ERROR: Model file missing.")
    exit()
model.eval()

# 2. Load Eyes
yolo = YOLO('yolov8n.pt')

# 3. Run Video
cap = cv2.VideoCapture(video_path)
track_history = {} 

print("Running Driver Alert System... Press 'q' to exit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret: break

    height, width, _ = frame.shape
    
    # Create a "Dashboard" area at the bottom
    dashboard_height = 100
    # Add black padding at the bottom for the dashboard
    frame_with_dash = cv2.copyMakeBorder(frame, 0, dashboard_height, 0, 0, cv2.BORDER_CONSTANT, value=[0,0,0])
    
    # Default Dashboard State
    alert_text = "CRUISE MODE"
    alert_color = (0, 255, 0) # Green

    # Detect
    results = yolo.track(frame, persist=True, verbose=False, classes=[0, 1, 3])

    if results[0].boxes.id is not None:
        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.int().cpu().numpy()
        clss = results[0].boxes.cls.int().cpu().numpy()

        persons = []
        vehicles = []
        for box, pid, cls in zip(boxes, ids, clss):
            if cls == 0: persons.append((box, pid))
            else: vehicles.append(box)

        # Draw Vehicles
        for vbox in vehicles:
            cv2.rectangle(frame_with_dash, (int(vbox[0]), int(vbox[1])), (int(vbox[2]), int(vbox[3])), (255, 200, 0), 1)

        # Process Persons
        max_danger_prob = 0.0 # Track the most dangerous person in the scene

        for box, pid in persons:
            x1, y1, x2, y2 = box
            
            # Rider Filter
            cx, cy = (x1+x2)/2, (y1+y2)/2
            is_rider = False
            for vbox in vehicles:
                vx1, vy1, vx2, vy2 = vbox
                if vx1 < cx < vx2 and vy1 < cy < vy2:
                    is_rider = True
                    break
            if is_rider: continue 

            # Normalize
            w = (x2-x1)/width
            h = (y2-y1)/height
            cx = (x1 + (x2-x1)/2)/width
            cy = (y1 + (y2-y1)/2)/height
            
            if pid not in track_history: track_history[pid] = []
            track_history[pid].append([cx, cy, w, h])
            if len(track_history[pid]) > 16: track_history[pid].pop(0)

            # Predict
            box_color = (0, 255, 0) # Default Green
            label = "Scanning..."
            
            if len(track_history[pid]) == 16:
                input_tensor = torch.Tensor([track_history[pid]]).to(device)
                with torch.no_grad():
                    prob = model(input_tensor).item()
                
                # Keep track of the highest danger in the frame
                if prob > max_danger_prob:
                    max_danger_prob = prob

                # --- NEW: 3-LEVEL WARNING LOGIC ---
                if prob > 0.75:
                    box_color = (0, 0, 255) # Red
                    label = f"DANGER {prob:.0%}"
                elif prob > 0.4:
                    box_color = (0, 255, 255) # Yellow
                    label = f"Careful {prob:.0%}"
                else:
                    box_color = (0, 255, 0) # Green
                    label = f"Safe {prob:.0%}"

            cv2.rectangle(frame_with_dash, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
            cv2.putText(frame_with_dash, label, (int(x1), int(y1)-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, box_color, 2)

        # --- UPDATE DASHBOARD BASED ON MAX DANGER ---
        if max_danger_prob > 0.75:
            alert_text = "!!! BRAKE NOW !!!"
            alert_color = (0, 0, 255) # Red
        elif max_danger_prob > 0.4:
            alert_text = "CAUTION: Pedestrian Crossing"
            alert_color = (0, 255, 255) # Yellow
        
        # Draw Dashboard Text
        cv2.putText(frame_with_dash, f"DRIVER ALERT: {alert_text}", (50, height + 60), 
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, alert_color, 3)
        
        # # Draw Probability Bar
        # bar_width = int(max_danger_prob * 300)
        # cv2.rectangle(frame_with_dash, (width - 350, height + 30), (width - 350 + bar_width, height + 70), alert_color, -1)
        # cv2.rectangle(frame_with_dash, (width - 350, height + 30), (width - 50, height + 70), (255, 255, 255), 2)
        # cv2.putText(frame_with_dash, "RISK LEVEL", (width - 350, height + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

    cv2.imshow("ADAS Dashboard", frame_with_dash)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

cap.release()
cv2.destroyAllWindows()