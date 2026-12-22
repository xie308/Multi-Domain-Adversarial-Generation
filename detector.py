"""Optional unmodified YOLO detector to compare real vs augmented training data."""
import argparse
from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
(ROOT / '.runtime').mkdir(exist_ok=True)
os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.runtime'))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['train', 'val'])
    p.add_argument('--data', required=True)
    p.add_argument('--weights', default='yolov8s.pt', help='Supply a local weight path for offline use')
    p.add_argument('--epochs', type=int, default=200)
    p.add_argument('--batch', type=int, default=16)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--device', default='0')
    p.add_argument('--name', default='yolov8s')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--split', choices=['val', 'test'], default='test')
    args = p.parse_args()
    from ultralytics import YOLO
    model = YOLO(args.weights)
    if args.mode == 'train':
        model.train(data=args.data, epochs=args.epochs, batch=args.batch, imgsz=args.imgsz,
                    device=args.device, seed=args.seed, project=str(ROOT / 'runs'), name=args.name)
    else:
        model.val(data=args.data, split=args.split, imgsz=args.imgsz, device=args.device)


if __name__ == '__main__':
    main()
