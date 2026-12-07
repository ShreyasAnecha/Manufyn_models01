"""Train the Stage-1 callout detector (YOLOv8-nano) on Manufyn drawings.

Workflow:
  1. Collect 200–500 representative drawings (mix of scans + CAD exports).
  2. Annotate tight boxes with LabelImg / Roboflow / CVAT in YOLO format,
     classes in this exact order (must match configs/pipeline.yaml):
        0 dimension_set  1 gdt_frame  2 datum  3 surface_finish
        4 note           5 thread_callout
  3. Put images in dataset/images/{train,val}, labels in dataset/labels/{train,val}.
  4. python scripts/train_detector.py
  5. Copy runs/detect/train/weights/best.pt -> models/callout_yolov8n.pt

Recall matters more than precision here (a missed callout is a missed
dimension in the report; a false box just yields empty OCR that Stage 4
discards). Hence conf threshold in the val step is set low.
"""
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]

DATA_YAML = ROOT / "dataset" / "data.yaml"
DATA_YAML.write_text(
    f"path: {ROOT / 'dataset'}\n"
    "train: images/train\nval: images/val\n"
    "names:\n  0: dimension_set\n  1: gdt_frame\n  2: datum\n"
    "  3: surface_finish\n  4: note\n  5: thread_callout\n"
)

model = YOLO("yolov8n.pt")
model.train(
    data=str(DATA_YAML),
    epochs=150, imgsz=1280, batch=8,
    degrees=5, scale=0.3, mosaic=0.5, fliplr=0.0,  # never mirror text
    patience=30,
)
metrics = model.val(conf=0.15)
print("Recall (missed callouts are the enemy):", metrics.box.r)
