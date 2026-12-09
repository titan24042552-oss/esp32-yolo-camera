import cv2
from ultralytics import YOLO

# ====== CHANGE THIS to the IP shown in Arduino Serial Monitor ======
ESP32_IP = "192.168.1.45"
# ===================================================================

STREAM_URL = f"http://{ESP32_IP}:81/stream"

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(STREAM_URL)
if not cap.isOpened():
    print("Cannot open stream:", STREAM_URL)
    print("Check: same Wi-Fi? correct IP? browser tab with the stream closed?")
    raise SystemExit

print("Stream opened. Press q in the video window to quit.")

while True:
    ret, frame = cap.read()
    if not ret:
        print("Lost frame, trying again...")
        continue

    results = model(frame, verbose=False)
    annotated = results[0].plot()

    cv2.imshow("ESP32-CAM + YOLO", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()
