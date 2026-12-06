"""Stage 1: run multi-person pose estimation + tracking over the video."""
import sys
import time
import cv2
import numpy as np
from .skeleton import LSHO, RSHO, LHIP, RHIP, LKNE, RKNE

FEAT_DIM = 108


def _hist(roi, mask):
    hs = cv2.calcHist([roi], [0, 1], mask, [12, 4], [0, 180, 0, 256]).ravel()
    v = cv2.calcHist([roi], [2], mask, [6], [0, 256]).ravel()
    n = hs.sum()
    if n < 30:
        return np.full(54, np.nan, np.float32)
    return np.sqrt(np.concatenate([hs / n, v / n])).astype(np.float32)


def appearance(hsv, kp, box):
    """Colour signature of torso + thighs (clothing / skin), used to tell people apart."""
    Hh, Ww = hsv.shape[:2]
    x1, y1 = max(0, int(box[0])), max(0, int(box[1]))
    x2, y2 = min(Ww, int(box[2])), min(Hh, int(box[3]))
    out = []
    for idx in ([LSHO, RSHO, RHIP, LHIP], [LHIP, RHIP, RKNE, LKNE]):
        pts, c = kp[idx, :2], kp[idx, 2]
        if (c < 0.4).any() or x2 - x1 < 4 or y2 - y1 < 4:
            out.append(np.full(54, np.nan, np.float32))
            continue
        ctr = pts.mean(0)
        pts = ctr + 0.75 * (pts - ctr) - [x1, y1]
        roi = hsv[y1:y2, x1:x2]
        mask = np.zeros(roi.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts.astype(np.int32)], 255)
        out.append(_hist(roi, mask))
    return np.concatenate(out)


def extract(video, out_path, model="yolo11l-pose.pt", imgsz=960, start=0.0, end=None,
            stride=1, conf=0.3, device=0):
    from ultralytics import YOLO
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    f0 = int(start * fps)
    f1 = min(n, int(end * fps)) if end else n
    if f0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    m = YOLO(model)
    frame_idx = []
    D = {k: [] for k in ("fi", "tid", "box", "conf", "kp", "feat")}
    total = (f1 - f0 + stride - 1) // stride
    t0 = time.time()
    f = f0
    while f < f1:
        ok, frame = cap.read()
        if not ok:
            break
        if (f - f0) % stride == 0:
            res = m.track(frame, persist=True, tracker="bytetrack.yaml", imgsz=imgsz, conf=conf,
                          verbose=False, half=True, device=device)[0]
            i = len(frame_idx)
            frame_idx.append(f)
            if res.boxes is not None and len(res.boxes):
                boxes = res.boxes.xyxy.cpu().numpy()
                confs = res.boxes.conf.cpu().numpy()
                ids = (res.boxes.id.cpu().numpy().astype(int) if res.boxes.id is not None
                       else -np.ones(len(boxes), int))
                kps = res.keypoints.data.cpu().numpy()
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                for b, c, tid, kp in zip(boxes, confs, ids, kps):
                    D["fi"].append(i); D["tid"].append(tid); D["box"].append(b)
                    D["conf"].append(c); D["kp"].append(kp); D["feat"].append(appearance(hsv, kp, b))
            if i % 300 == 0 and i:
                el = time.time() - t0
                sys.stderr.write(f"\r  pose: {i}/{total} frames  {i / el:.1f} fps  "
                                 f"ETA {(total - i) / (i / el) / 60:.1f} min   ")
                sys.stderr.flush()
        f += 1
    cap.release()
    sys.stderr.write("\n")
    np.savez_compressed(
        out_path, fps=fps, W=W, H=H, stride=stride, start=start, video=str(video),
        frame_idx=np.array(frame_idx, int),
        fi=np.array(D["fi"], int), tid=np.array(D["tid"], int),
        box=np.array(D["box"], np.float32).reshape(-1, 4), conf=np.array(D["conf"], np.float32),
        kp=np.array(D["kp"], np.float32).reshape(-1, 17, 3),
        feat=np.array(D["feat"], np.float32).reshape(-1, FEAT_DIM))
