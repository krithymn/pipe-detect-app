"""
Local inference server for pipe detection.
Place this file next to best.pt and run:
    pip install fastapi uvicorn ultralytics pillow python-multipart
    python server.py
"""

import base64, io
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from ultralytics import YOLO
from ultralytics.utils.plotting import colors as yolo_colors
from PIL import Image
import numpy as np
import cv2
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


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")

    results = model(img)[0]
    boxes = results.boxes

    counts: dict[str, int] = {}
    confidences: list[float] = []

    for cls_id, conf in zip(boxes.cls.tolist(), boxes.conf.tolist()):
        name = model.names[int(cls_id)]
        counts[name] = counts.get(name, 0) + 1
        confidences.append(conf)

    total = int(boxes.shape[0])
    avg_conf = round(float(np.mean(confidences)) * 100) if confidences else 0

    # Draw one numbered box per detection. Convert BGR back to RGB for Pillow.
    canvas = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    draw_numbered_boxes(
        canvas, boxes.xyxy.tolist(), boxes.cls.tolist(),
        lambda cls_id: yolo_colors(cls_id, bgr=True),
    )
    annotated = Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB))
    buf = io.BytesIO()
    annotated.save(buf, format="JPEG", quality=90)
    image_b64 = base64.b64encode(buf.getvalue()).decode()

    class_colors = {
        model.names[i]: "#{:02x}{:02x}{:02x}".format(*yolo_colors(i, bgr=False))
        for i in model.names
    }

    return {"total": total, "counts": counts, "confidence": avg_conf, "image_base64": image_b64, "colors": class_colors}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
