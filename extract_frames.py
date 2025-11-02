import cv2, os, sys

if len(sys.argv) < 2:
    print("Usage: python extract_frames.py <video_path>")
    sys.exit(1)

video = sys.argv[1]
out_dir = "data/frames"
os.makedirs(out_dir, exist_ok=True)

cap = cv2.VideoCapture(video)
i = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    cv2.imwrite(f"{out_dir}/frame_{i:04d}.jpg", frame)
    i += 1
cap.release()
print(f"Extracted {i} frames to {out_dir}")
