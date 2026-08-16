import cv2
import numpy as np
import onnxruntime as ort
import time
import os
import csv
import psutil
from datetime import datetime

# Configuration
MODEL_PATH = "best.onnx"
IMAGE_PATH = "test.jpg"
OUTPUT_IMAGE = "output.jpg"
CSV_LOG = "edge_metrics.csv"
IMG_SIZE = 320
CONFIDENCE = 0.25
NMS_THRESHOLD = 0.45

# Fault Classes mapping from faults.yaml
CLASS_NAMES = {
    0: "black_core", 1: "crack", 2: "finger", 3: "star_crack",
    4: "thick_line", 5: "corner", 6: "fragment", 7: "scratch",
    8: "printing_error", 9: "horizontal_dislocation",
    10: "vertical_dislocation", 11: "short_circuit"
}

print("\nLoading GE-YOLO ONNX model on Raspberry Pi...\n")
session = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
input_name = session.get_inputs()[0].name

img_orig = cv2.imread(IMAGE_PATH)
if img_orig is None:
    print(f"Error: {IMAGE_PATH} not found!")
    exit()

h_orig, w_orig = img_orig.shape[:2]

# 1. Preprocessing (Resize, Normalize, Transpose channels to CHW, Batch dimension)
img_resized = cv2.resize(img_orig, (IMG_SIZE, IMG_SIZE))
img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
img_normalized = img_rgb.astype(np.float32) / 255.0
img_transposed = np.transpose(img_normalized, (2, 0, 1))  
input_tensor = np.expand_dims(img_transposed, axis=0)      

# System Metrics Helper Functions
def get_cpu_temp():
    try:
        temp = os.popen("vcgencmd measure_temp").readline()
        return float(temp.replace("temp=", "").replace("'C\n", ""))
    except:
        return 0.0

def get_ram_usage():
    ram = psutil.virtual_memory()
    return round(ram.used / (1024 ** 3), 2)

# Warmup run to initialize hardware
_ = session.run(None, {input_name: input_tensor})

# 2. Run Inference
cpu_before = psutil.cpu_percent(interval=0.5)
start_time = time.time()

outputs = session.run(None, {input_name: input_tensor})

end_time = time.time()
inference_time = (end_time - start_time) * 1000
fps = 1000 / inference_time
cpu_after = psutil.cpu_percent(interval=0.5)
cpu_usage = (cpu_before + cpu_after) / 2
cpu_temp = get_cpu_temp()
ram_usage = get_ram_usage()

# 3. Post-processing (Parser & NMS)
# Output shape: [1, 16, 2100] -> [16, 2100] (4 box coords + 12 class probabilities)
predictions = np.squeeze(outputs[0])  

boxes = predictions[:4, :].T        # xywh coordinates
scores = predictions[4:, :].T       # Class confidences

class_ids = np.argmax(scores, axis=1)
confidences = np.max(scores, axis=1)

# Filter lower confidences
keep_idx = confidences >= CONFIDENCE
boxes = boxes[keep_idx]
confidences = confidences[keep_idx]
class_ids = class_ids[keep_idx]

# Convert box format from Center X, Center Y, Width, Height -> X1, Y1, X2, Y2
x_center, y_center, width, height = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
x1 = (x_center - width / 2)
y1 = (y_center - height / 2)
x2 = (x_center + width / 2)
y2 = (y_center + height / 2)
boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1)

# Apply OpenCV Non-Maximum Suppression to filter overlapping boxes
indices = cv2.dnn.NMSBoxes(boxes_xyxy.tolist(), confidences.tolist(), CONFIDENCE, NMS_THRESHOLD)

print("--------------------------------------------------")
print("Detected Faults")
print("--------------------------------------------------\n")

count = 1
if len(indices) > 0:
    for i in indices.flatten():
        box = boxes_xyxy[i]
        conf = confidences[i]
        cls_id = class_ids[i]
        label = CLASS_NAMES.get(cls_id, f"Class {cls_id}")

        # Scale coordinates back to match original image size
        x1_scaled = int(box[0] * (w_orig / IMG_SIZE))
        y1_scaled = int(box[1] * (h_orig / IMG_SIZE))
        x2_scaled = int(box[2] * (w_orig / IMG_SIZE))
        y2_scaled = int(box[3] * (h_orig / IMG_SIZE))

        # Boundary checks
        x1_scaled, y1_scaled = max(0, x1_scaled), max(0, y1_scaled)
        x2_scaled, y2_scaled = min(w_orig, x2_scaled), min(h_orig, y2_scaled)

        # Draw boxes and text on image
        cv2.rectangle(img_orig, (x1_scaled, y1_scaled), (x2_scaled, y2_scaled), (255, 255, 255), 2)
        cv2.putText(img_orig, f"{label} {conf:.2f}", (x1_scaled, y1_scaled - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        print(f"[{count}] {label:<20} Confidence : {conf:.2f}")
        count += 1

cv2.imwrite(OUTPUT_IMAGE, img_orig)
model_size = round(os.path.getsize(MODEL_PATH) / (1024 * 1024), 2)

# Print Edge Performance Table
print("\n--------------------------------------------------")
print(" EDGE DEPLOYMENT PERFORMANCE (ONNX)")
print("--------------------------------------------------")
print("+----------------------+------------------+")
print("| Metric               | Value            |")
print("+----------------------+------------------+")
print(f"| Inference Time       | {inference_time:.2f} ms         |")
print(f"| FPS                  | {fps:.2f}            |")
print(f"| CPU Usage            | {cpu_usage:.2f} %          |")
print(f"| CPU Temperature      | {cpu_temp:.2f} °C         |")
print(f"| RAM Usage            | {ram_usage:.2f} GB         |")
print(f"| Model Size           | {model_size:.2f} MB         |")
print("+----------------------+------------------+")

# Save Metrics Log
file_exists = os.path.isfile(CSV_LOG)
with open(CSV_LOG, mode='a', newline='') as file:
    writer = csv.writer(file)
    if not file_exists:
        writer.writerow(["Timestamp", "Inference_Time_ms", "FPS", "CPU_Usage_percent", "CPU_Temperature_C", "RAM_Usage_GB", "Model_Size_MB"])
    writer.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), round(inference_time, 2), round(fps, 2), round(cpu_usage, 2), round(cpu_temp, 2), round(ram_usage, 2), round(model_size, 2)])

print(f"\nCSV metrics saved as: {CSV_LOG}")
print(f"Output image saved as: {OUTPUT_IMAGE}")
print("\nONNX edge inference completed successfully ✅")
