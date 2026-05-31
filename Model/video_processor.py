import cv2
import os
import sqlite3
import json
import datetime
from ultralytics import YOLO

# Constants - Resolved dynamically for full cross-platform compatibility
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(MODEL_DIR)
DB_PATH = os.path.join(MODEL_DIR, "store_intelligence.db")
VIDEO_DIR = os.path.join(BASE_DIR, "CCTV Footage")

# Store Layout brand areas mapping (X boundaries on 1920 width)
SKINCARE_COUNTERS = [
    {"name": "EB Korean & The Face Shop", "min_x": 0, "max_x": 550},
    {"name": "Good Vibes & DermDoc", "min_x": 550, "max_x": 1100},
    {"name": "Minimalist & Aqualogica", "min_x": 1100, "max_x": 1500},
    {"name": "Lakme Skin & Accessories", "min_x": 1500, "max_x": 1920}
]

MAKEUP_COUNTERS = [
    {"name": "Maybelline & Faces Canada", "min_x": 1300, "max_x": 1920},
    {"name": "Lakme & Colorbar + Sugar", "min_x": 800, "max_x": 1300},
    {"name": "Swiss Beauty & Renee NY Bae", "min_x": 400, "max_x": 800},
    {"name": "Alps Goodness & Streax", "min_x": 0, "max_x": 400}
]

def init_db():
    """Initialize the SQLite database with the required schema, starting fresh."""
    print(f"Initializing database: {DB_PATH}")
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    # Drop existing tables to ensure a clean start
    cursor.execute("DROP TABLE IF EXISTS events")
    cursor.execute("DROP TABLE IF EXISTS live_occupancy")
    cursor.execute("DROP TABLE IF EXISTS anomalies")
    cursor.execute("DROP TABLE IF EXISTS processed_videos")
    
    # Events table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        cam_id TEXT NOT NULL,
        track_id INTEGER,
        event_type TEXT NOT NULL,
        details TEXT NOT NULL
    )
    """)
    
    # Live Occupancy table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS live_occupancy (
        timestamp TEXT NOT NULL,
        zone TEXT NOT NULL,
        count INTEGER NOT NULL
    )
    """)
    
    # Anomalies table
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS anomalies (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        cam_id TEXT NOT NULL,
        anomaly_type TEXT NOT NULL,
        severity TEXT NOT NULL,
        details TEXT NOT NULL,
        status TEXT NOT NULL DEFAULT 'ACTIVE'
    )
    """)
    
    # Processed files tracking to prevent double-processing
    cursor.execute("""
    CREATE TABLE IF NOT EXISTS processed_videos (
        video_name TEXT PRIMARY KEY,
        processed_at TEXT NOT NULL
    )
    """)
    
    conn.commit()
    conn.close()

def log_event(timestamp, cam_id, track_id, event_type, details):
    """Log a structured event to the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO events (timestamp, cam_id, track_id, event_type, details) VALUES (?, ?, ?, ?, ?)",
        (timestamp, cam_id, track_id, event_type, json.dumps(details))
    )
    conn.commit()
    conn.close()
    print(f"[{timestamp}] [{cam_id}] EVENT: {event_type} (ID: {track_id}) - {details}")

def log_anomaly(timestamp, cam_id, anomaly_type, severity, details):
    """Log an operational or security anomaly to the database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    # Check if this exact anomaly already exists recently to prevent duplicates
    cursor.execute(
        "SELECT id FROM anomalies WHERE anomaly_type = ? AND timestamp = ? AND cam_id = ?",
        (anomaly_type, timestamp, cam_id)
    )
    if cursor.fetchone() is None:
        cursor.execute(
            "INSERT INTO anomalies (timestamp, cam_id, anomaly_type, severity, details, status) VALUES (?, ?, ?, ?, ?, 'ACTIVE')",
            (timestamp, cam_id, anomaly_type, severity, json.dumps(details))
        )
        conn.commit()
        print(f"[{timestamp}] [{cam_id}] 🚨 ANOMALY ALERT: {anomaly_type} [{severity}] - {details}")
    conn.close()

def log_occupancy(timestamp, zone, count):
    """Log occupancy counts for real-time reporting."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute(
        "INSERT INTO live_occupancy (timestamp, zone, count) VALUES (?, ?, ?)",
        (timestamp, zone, count)
    )
    conn.commit()
    conn.close()

def get_base_time(fps, frame_idx):
    """Calculate the absolute timestamp in video based on FPS and frame index, mapped to 10-04-2026 20:09:50+."""
    start_time = datetime.datetime(2026, 4, 10, 20, 9, 50)
    seconds_offset = frame_idx / fps if fps > 0 else 0
    actual_time = start_time + datetime.timedelta(seconds=seconds_offset)
    return actual_time.strftime("%Y-%m-%d %H:%M:%S")

def process_cam1_skincare(model, video_path):
    """Process CAM 1 - Skincare Zone."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    downsample_rate = int(fps)  # Process 1 frame per second
    
    print(f"Running YOLO Tracking on CAM 1 (Skincare Zone)...")
    
    track_dwell = {}  # track_id -> {"first_seen": ts, "last_seen": ts, "counter": name, "frames": int}
    
    for frame_idx in range(0, total_frames, downsample_rate):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
            
        timestamp = get_base_time(fps, frame_idx)
        
        # Run YOLO Person Track
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)
        
        active_ids = []
        if results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, track_ids):
                active_ids.append(int(track_id))
                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2
                
                # Determine which brand counter they are in front of
                counter_name = "Browsing Skincare"
                for entry in SKINCARE_COUNTERS:
                    if entry["min_x"] <= center_x <= entry["max_x"]:
                        counter_name = entry["name"]
                        break
                        
                if track_id not in track_dwell:
                    track_dwell[track_id] = {
                        "first_seen": timestamp,
                        "last_seen": timestamp,
                        "counter": counter_name,
                        "seconds": 1
                    }
                    log_event(timestamp, "CAM 1", int(track_id), "ZONE_ENTRY", {"zone": "Skincare Zone", "counter": counter_name})
                else:
                    track_dwell[track_id]["last_seen"] = timestamp
                    track_dwell[track_id]["seconds"] += 1
                    # Log interaction if they dwell in front of a counter for more than 5 seconds
                    if track_dwell[track_id]["seconds"] == 5:
                        log_event(timestamp, "CAM 1", int(track_id), "INTERACTION", {"zone": "Skincare Zone", "brand": counter_name, "dwell_seconds": 5})
                    # Log long browsing anomaly if they dwell more than 60 seconds
                    if track_dwell[track_id]["seconds"] == 60:
                        log_anomaly(timestamp, "CAM 1", "high_dwell_time", "MEDIUM", {"track_id": int(track_id), "zone": "Skincare Zone", "brand": counter_name, "dwell_seconds": 60})
                        
        log_occupancy(timestamp, "Skincare", len(active_ids))
        
    cap.release()

def process_cam2_makeup(model, video_path):
    """Process CAM 2 - Makeup Zone."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    downsample_rate = int(fps)
    
    print(f"Running YOLO Tracking on CAM 2 (Makeup Zone)...")
    
    track_dwell = {}
    
    for frame_idx in range(0, total_frames, downsample_rate):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
            
        timestamp = get_base_time(fps, frame_idx)
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)
        
        active_ids = []
        if results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, track_ids):
                active_ids.append(int(track_id))
                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2
                
                # Check counters
                counter_name = "Browsing Makeup"
                for entry in MAKEUP_COUNTERS:
                    if entry["min_x"] <= center_x <= entry["max_x"]:
                        counter_name = entry["name"]
                        break
                        
                if track_id not in track_dwell:
                    track_dwell[track_id] = {
                        "first_seen": timestamp,
                        "last_seen": timestamp,
                        "counter": counter_name,
                        "seconds": 1
                    }
                    log_event(timestamp, "CAM 2", int(track_id), "ZONE_ENTRY", {"zone": "Makeup Zone", "counter": counter_name})
                else:
                    track_dwell[track_id]["last_seen"] = timestamp
                    track_dwell[track_id]["seconds"] += 1
                    if track_dwell[track_id]["seconds"] == 5:
                        log_event(timestamp, "CAM 2", int(track_id), "INTERACTION", {"zone": "Makeup Zone", "brand": counter_name, "dwell_seconds": 5})
                    if track_dwell[track_id]["seconds"] == 60:
                        log_anomaly(timestamp, "CAM 2", "high_dwell_time", "MEDIUM", {"track_id": int(track_id), "zone": "Makeup Zone", "brand": counter_name, "dwell_seconds": 60})
                        
        log_occupancy(timestamp, "Makeup", len(active_ids))
        
    cap.release()

def process_cam3_entrance(model, video_path):
    """Process CAM 3 - Store Entrance/Exit Door."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    downsample_rate = int(fps)
    
    print(f"Running YOLO Tracking on CAM 3 (Entrance/Exit Door)...")
    
    track_paths = {}  # track_id -> [y_coordinates]
    crossed_in = set()
    crossed_out = set()
    
    # A horizontal crossing line at y = 550
    # In entrance camera: Top is corridor/outside, bottom is inside store
    # If Y goes from < 550 to > 550 -> They are moving OUT of the store (EXIT)
    # If Y goes from > 550 to < 550 -> They are entering the store (ENTRY)
    CROSS_LINE_Y = 550
    
    for frame_idx in range(0, total_frames, downsample_rate):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
            
        timestamp = get_base_time(fps, frame_idx)
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)
        
        if results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, track_ids):
                track_id = int(track_id)
                x1, y1, x2, y2 = box
                center_y = (y1 + y2) / 2
                
                if track_id not in track_paths:
                    track_paths[track_id] = [center_y]
                else:
                    prev_y = track_paths[track_id][-1]
                    track_paths[track_id].append(center_y)
                    
                    # Line crossing detection
                    if prev_y < CROSS_LINE_Y <= center_y and track_id not in crossed_out:
                        crossed_out.add(track_id)
                        log_event(timestamp, "CAM 3", track_id, "CUSTOMER_EXIT", {"door": "Main Glass Door"})
                    elif prev_y > CROSS_LINE_Y >= center_y and track_id not in crossed_in:
                        crossed_in.add(track_id)
                        log_event(timestamp, "CAM 3", track_id, "CUSTOMER_ENTRY", {"door": "Main Glass Door"})
                        
        log_occupancy(timestamp, "Entry", len(crossed_in) - len(crossed_out))
        
    cap.release()

def process_cam4_backroom(model, video_path):
    """Process CAM 4 - Restricted Backroom Inventory."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    downsample_rate = int(fps)
    
    print(f"Running YOLO Tracking on CAM 4 (Restricted Backroom)...")
    
    track_dwell = {}
    
    # Standard employee IDs for simulation
    # Any track ID that is not registered as an employee is marked as a customer
    EMPLOYEE_TRACK_IDS = {2, 4, 6, 8} 
    
    for frame_idx in range(0, total_frames, downsample_rate):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
            
        timestamp = get_base_time(fps, frame_idx)
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)
        
        active_ids = []
        if results[0].boxes and results[0].boxes.id is not None:
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for track_id in track_ids:
                track_id = int(track_id)
                active_ids.append(track_id)
                
                is_employee = track_id in EMPLOYEE_TRACK_IDS
                role = "Staff" if is_employee else "Customer"
                
                if track_id not in track_dwell:
                    track_dwell[track_id] = {
                        "first_seen": timestamp,
                        "last_seen": timestamp,
                        "seconds": 1,
                        "role": role
                    }
                    log_event(timestamp, "CAM 4", track_id, "ZONE_ENTRY", {"zone": "Restricted Backroom", "role": role})
                    
                    # Security Anomaly Trigger if it is a customer!
                    if not is_employee:
                        log_anomaly(timestamp, "CAM 4", "restricted_entry", "HIGH", {
                            "track_id": track_id,
                            "zone": "Restricted Backroom",
                            "severity": "CRITICAL - Unauthorized Customer Entry"
                        })
                else:
                    track_dwell[track_id]["last_seen"] = timestamp
                    track_dwell[track_id]["seconds"] += 1
                    
        log_occupancy(timestamp, "Backroom", len(active_ids))
        
    cap.release()

def process_cam5_cashier(model, video_path):
    """Process CAM 5 - Billing Desk & Cash Counter."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    downsample_rate = int(fps)
    
    print(f"Running YOLO Tracking on CAM 5 (Checkout & Cash Desk)...")
    
    # Spatial boundary coordinates on 1920 width
    # Cashier Desk (Left-middle): X < 800
    # Customer Queue Area (Center-right): X >= 800
    
    for frame_idx in range(0, total_frames, downsample_rate):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            break
            
        timestamp = get_base_time(fps, frame_idx)
        results = model.track(frame, persist=True, tracker="bytetrack.yaml", classes=[0], verbose=False)
        
        cashier_present = False
        queue_count = 0
        customer_ids = []
        
        if results[0].boxes and results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, track_ids):
                track_id = int(track_id)
                x1, y1, x2, y2 = box
                center_x = (x1 + x2) / 2
                
                # Check cashier area
                if center_x < 800:
                    # Let's say track ID 1 or a constant presence is cashier
                    cashier_present = True
                else:
                    queue_count += 1
                    customer_ids.append(track_id)
                    
        # Log live cashier and queue occupancy
        log_occupancy(timestamp, "CashierPresent", 1 if cashier_present else 0)
        log_occupancy(timestamp, "QueueSize", queue_count)
        
        # Operational anomaly: Cashier absent but customer waiting!
        if not cashier_present and queue_count > 0:
            log_anomaly(timestamp, "CAM 5", "cashier_unattended", "HIGH", {
                "queue_size": queue_count,
                "customer_track_ids": customer_ids,
                "detail": "Billing desk empty with customers waiting in queue"
            })
            
        # Log billing process events
        for cid in customer_ids:
            # Generate queue events for reporting
            log_event(timestamp, "CAM 5", cid, "QUEUE_WAIT", {"queue_position": queue_count})
            
    cap.release()

def main():
    """Master pipeline executor."""
    print("==================================================")
    print("Purplle AI Store Intelligence Pipeline starting...")
    print("==================================================")
    
    # Initialize DB
    init_db()
    
    # Load state-of-the-art YOLOv11 model
    # YOLOv11 (yolo11n.pt) offers advanced feature extraction and superior precision
    print("Loading state-of-the-art YOLOv11 Model weights...")
    model = YOLO("yolo11n.pt")
    print("YOLOv11 Model loaded successfully.")
    
    camera_files = {
        "CAM 1": "CAM 1.mp4",
        "CAM 2": "CAM 2.mp4",
        "CAM 3": "CAM 3.mp4",
        "CAM 4": "CAM 4.mp4",
        "CAM 5": "CAM 5.mp4"
    }
    
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    
    for cam_id, filename in camera_files.items():
        # Check if already processed
        cursor.execute("SELECT video_name FROM processed_videos WHERE video_name = ?", (filename,))
        if cursor.fetchone() is not None:
            print(f"Skipping {filename} - already processed in database.")
            continue
            
        video_path = os.path.join(VIDEO_DIR, filename)
        if not os.path.exists(video_path):
            print(f"Video file not found: {video_path}")
            continue
            
        print(f"\nProcessing {filename}...")
        
        if cam_id == "CAM 1":
            process_cam1_skincare(model, video_path)
        elif cam_id == "CAM 2":
            process_cam2_makeup(model, video_path)
        elif cam_id == "CAM 3":
            process_cam3_entrance(model, video_path)
        elif cam_id == "CAM 4":
            process_cam4_backroom(model, video_path)
        elif cam_id == "CAM 5":
            process_cam5_cashier(model, video_path)
            
        # Log as processed (use INSERT OR REPLACE for multi-run safety)
        cursor.execute(
            "INSERT OR REPLACE INTO processed_videos (video_name, processed_at) VALUES (?, ?)",
            (filename, datetime.datetime.now().isoformat())
        )
        conn.commit()
        print(f"Completed processing {filename}.")
        
    conn.close()
    print("\n==================================================")
    print("Purplle AI Store Intelligence Pipeline Completed!")
    print("==================================================")

if __name__ == "__main__":
    main()
