from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import io
import base64
def draw_numbered_boxes(image, boxes, class_ids, color_for_class):
    """Draw IDs 1..N, ordered by box center height then horizontal position.

    IDs restart for each photo; they are not persistent tracking IDs.
    """
    detections = sorted(
        zip(boxes, class_ids),
        key=lambda item: (
            (item[0][1] + item[0][3]) / 2,
            (item[0][0] + item[0][2]) / 2,
        ),
    )
    height, width = image.shape[:2]
    for number, (box, cls_id) in enumerate(detections, start=1):
        x1, y1, x2, y2 = map(int, box)
        color = color_for_class(int(cls_id))
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)
        label = str(number)
        # Keep the number near the pipe center, with a contrasting background.
        scale = max(0.3, min(0.7, (y2 - y1) / 65))
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
        left = max(0, min(width - tw - 4, (x1 + x2 - tw) // 2 - 2))
        top = max(0, min(height - th - baseline - 4, (y1 + y2 - th) // 2 - 2))
        cv2.rectangle(image, (left, top), (left + tw + 4, top + th + baseline + 4), (0, 0, 0), -1)
        cv2.putText(image, label, (left + 2, top + th + 2),
                    cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 1, cv2.LINE_AA)
    return image

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = YOLO("best.pt")

class_colors = {
    "circular pipe"    : (0, 0, 255),
    "rectangular pipe" : (0, 165, 255),
    "c"                : (255, 0, 255),
    "no hole pipe"     : (255, 0, 0)
}

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    contents = await file.read()
    pil_img = Image.open(io.BytesIO(contents)).convert("RGB")
    img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)

    # Resize to max 1024px to reduce memory + inference time on free tier
    h, w = img.shape[:2]
    if max(h, w) > 1024:
        scale = 1024 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))

    results = model.predict(source=img, conf=0.25, imgsz=640)
    r = results[0]

    class_counts = {}
    for cls in r.boxes.cls:
        name = model.names[int(cls)]
        class_counts[name] = class_counts.get(name, 0) + 1

    total = len(r.boxes)

    confs = r.boxes.conf.tolist()
    avg_confidence = round(sum(confs) / len(confs) * 100) if confs else 0

    draw_numbered_boxes(
        img, r.boxes.xyxy.tolist(), r.boxes.cls.tolist(),
        lambda cls_id: class_colors.get(model.names[cls_id], (255, 255, 255)),
    )

    _, buffer = cv2.imencode(".jpg", img)
    img_b64 = base64.b64encode(buffer).decode("utf-8")

    return {
        "total": total,
        "counts": class_counts,
        "confidence": avg_confidence,
        "image_base64": img_b64
    }
