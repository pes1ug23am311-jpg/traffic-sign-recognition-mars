import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

class_names = [
    'Speed limit 20', 'Speed limit 30', 'Speed limit 50', 'Speed limit 60',
    'Speed limit 70', 'Speed limit 80', 'End speed limit 80', 'Speed limit 100',
    'Speed limit 120', 'No passing', 'No passing heavy vehicles',
    'Right of way at intersection', 'Priority road', 'Yield', 'Stop',
    'No vehicles', 'No heavy vehicles', 'Do not enter', 'General caution',
    'Dangerous curve left', 'Dangerous curve right', 'Double curve',
    'Bumpy road', 'Slippery road', 'Road narrows right', 'Road work',
    'Traffic signals', 'Pedestrians', 'Children crossing', 'Bicycles crossing',
    'Ice/Snow', 'Wild animals crossing', 'End all restrictions',
    'Turn right ahead', 'Turn left ahead', 'Ahead only', 'Go straight or right',
    'Go straight or left', 'Keep right', 'Keep left', 'Roundabout mandatory',
    'End no passing', 'End no passing heavy vehicles'
]

class TrafficSignNet(nn.Module):
    def __init__(self, num_classes=43):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 256), nn.ReLU(), nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))

# Load model
print("Loading model...")
device = torch.device('cpu')
model = TrafficSignNet()
model.load_state_dict(torch.load('traffic_sign_model.pth', map_location=device))
model.eval()
print("Model loaded!")

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

def classify_roi(image, x, y, w, h):
    roi = image[y:y+h, x:x+w]
    if roi.size == 0:
        return "Unknown", 0.0
    pil_img = Image.fromarray(cv2.cvtColor(roi, cv2.COLOR_BGR2RGB))
    tensor = transform(pil_img).unsqueeze(0)
    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.softmax(outputs, dim=1)
        confidence, predicted = probs.max(1)
    return class_names[predicted.item()], confidence.item() * 100

def detect_regions(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

    red1 = cv2.inRange(hsv, np.array([0, 70, 50]), np.array([10, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([160, 70, 50]), np.array([180, 255, 255]))
    red_mask = cv2.add(red1, red2)
    blue_mask = cv2.inRange(hsv, np.array([100, 70, 50]), np.array([130, 255, 255]))
    yellow_mask = cv2.inRange(hsv, np.array([20, 70, 50]), np.array([35, 255, 255]))

    combined = cv2.add(red_mask, cv2.add(blue_mask, yellow_mask))
    kernel = np.ones((5, 5), np.uint8)
    combined = cv2.morphologyEx(combined, cv2.MORPH_CLOSE, kernel)
    combined = cv2.morphologyEx(combined, cv2.MORPH_OPEN, kernel)
    combined = cv2.dilate(combined, kernel, iterations=2)

    contours, _ = cv2.findContours(combined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]

    regions = []
    for c in contours:
        area = cv2.contourArea(c)
        if area > 2000:
            x, y, w, h = cv2.boundingRect(c)
            aspect = w / float(h)
            if 0.4 < aspect < 2.2:
                regions.append((x, y, w, h))
    return regions

def draw_ui(image, detections):
    h, w = image.shape[:2]
    panel_w = 320
    canvas = np.zeros((h, w + panel_w, 3), dtype=np.uint8)
    canvas[:, :w] = image
    cv2.rectangle(canvas, (w, 0), (w + panel_w, h), (40, 40, 40), -1)

    cv2.rectangle(canvas, (w, 0), (w + panel_w, 60), (30, 30, 30), -1)
    cv2.putText(canvas, "TRAFFIC SIGN", (w + 10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.putText(canvas, "DETECTOR", (w + 10, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
    cv2.line(canvas, (w, 60), (w + panel_w, 60), (60, 60, 60), 2)

    cv2.putText(canvas, f"Signs Found: {len(detections)}", (w + 10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.line(canvas, (w, 105), (w + panel_w, 105), (60, 60, 60), 1)

    colors = [(0, 0, 255), (0, 255, 0), (255, 100, 0), (0, 200, 255)]

    for i, (x, y, dw, dh, label, conf) in enumerate(detections):
        color = colors[i % len(colors)]

        cv2.rectangle(image, (x, y), (x + dw, y + dh), color, 3)
        label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        cv2.rectangle(image, (x, y - 35), (x + label_size[0] + 10, y), color, -1)
        cv2.putText(image, label, (x + 5, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        corner_size = 15
        cv2.line(image, (x, y), (x + corner_size, y), (255, 255, 255), 2)
        cv2.line(image, (x, y), (x, y + corner_size), (255, 255, 255), 2)
        cv2.line(image, (x + dw, y), (x + dw - corner_size, y), (255, 255, 255), 2)
        cv2.line(image, (x + dw, y), (x + dw, y + corner_size), (255, 255, 255), 2)

        canvas[:h, :w] = image

        panel_y = 120 + i * 130
        if panel_y + 120 < h:
            cv2.circle(canvas, (w + 20, panel_y + 15), 12, color, -1)
            cv2.putText(canvas, str(i + 1), (w + 15, panel_y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(canvas, label, (w + 40, panel_y + 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 2)
            cv2.putText(canvas, f"Confidence: {conf:.1f}%", (w + 15, panel_y + 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1)
            cv2.line(canvas, (w + 10, panel_y + 110),
                     (w + panel_w - 10, panel_y + 110), (60, 60, 60), 1)

    cv2.rectangle(canvas, (w, h - 35), (w + panel_w, h), (30, 30, 30), -1)
    cv2.putText(canvas, "Press any key to exit", (w + 10, h - 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (100, 100, 100), 1)

    return canvas

def run_on_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"Could not load image: {image_path}")
        return

    img = cv2.resize(img, (500, 500))
    regions = detect_regions(img)
    detections = []

    for (x, y, w, h) in regions:
        label, conf = classify_roi(img, x, y, w, h)
        detections.append((x, y, w, h, label, conf))
        print(f"  -> {label} ({conf:.1f}% confidence)")

    if not detections:
        print("No signs detected.")

    result = draw_ui(img, detections)
    cv2.imshow("Traffic Sign Detection System", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def run_on_webcam():
    cap = cv2.VideoCapture(0)
    print("Webcam started. Press Q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_resized = cv2.resize(frame, (500, 400))
        regions = detect_regions(frame_resized)
        detections = []
        for (x, y, w, h) in regions:
            label, conf = classify_roi(frame_resized, x, y, w, h)
            detections.append((x, y, w, h, label, conf))
        result = draw_ui(frame_resized, detections)
        cv2.imshow("Traffic Sign Detection - Live", result)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# ---- MAIN ----
print("=" * 40)
print("  TRAFFIC SIGN DETECTION SYSTEM")
print("=" * 40)
print("1 - Test on an image file")
print("2 - Use webcam live")
print("-" * 40)
choice = input("Enter 1 or 2: ")

if choice == "1":
    path = input("Enter image path: ").strip().strip('"')
    run_on_image(path)
elif choice == "2":
    run_on_webcam()
else:
    print("Invalid choice")