import cv2
import os

MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(MODEL_DIR)
video_dir = os.path.join(BASE_DIR, "CCTV Footage")
model_dir = MODEL_DIR

videos = [f"CAM {i}.mp4" for i in range(1, 6)]

for video in videos:
    path = os.path.join(video_dir, video)
    print(f"\nAnalyzing: {video}")
    if not os.path.exists(path):
        print(f"File not found: {path}")
        continue
    
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        print(f"Failed to open video: {video}")
        continue
        
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frame_count / fps if fps > 0 else 0
    
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps:.2f}")
    print(f"  Total Frames: {frame_count}")
    print(f"  Duration: {duration:.2f} seconds ({duration/60:.2f} minutes)")
    
    # Save a frame at 20% mark to see what the camera is viewing
    frame_idx = int(frame_count * 0.2)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, frame = cap.read()
    if ret:
        out_path = os.path.join(model_dir, f"frame_{video.replace('.mp4', '')}.jpg")
        cv2.imwrite(out_path, frame)
        print(f"  Saved sample frame to: {out_path}")
    else:
        print("  Failed to extract frame")
        
    cap.release()
