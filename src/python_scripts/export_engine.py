from ultralytics import YOLO
import argparse

parser = argparse.ArgumentParser()
parser.add_argument('--model_path', required=True, help='model path')
args = parser.parse_args()

model = YOLO(args.model_path)

engine_path = model.export(
    format="engine",
    imgsz=(640, 480),
    device=0,
    half=True,
    dynamic=False,
    batch=1,
    workspace=2,
)
print("Exported TensorRT engine:", engine_path)