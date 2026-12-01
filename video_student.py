"""Последовательное чтение видео и анализ движения."""
import cv2
import numpy as np


def read_frames(path, stride=2, width=640, max_frames=None):
    if stride <= 0 or width <= 0 or (max_frames is not None and max_frames <= 0):
        raise ValueError('Invalid parameters')
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0:
            raise ValueError('Cannot open video')
        frame = count = 0
        while max_frames is None or count < max_frames:
            ok, image = cap.read()
            if not ok:
                break
            if frame % stride == 0:
                h, w = image.shape[:2]
                resized = cv2.resize(image, (width, max(1, round(h * width / w))))
                yield dict(frame=frame, time_s=frame/fps, image=resized)
                count += 1
            frame += 1
    finally:
        cap.release()


def motion_mask(previous, current, threshold=25, min_area=25):
    a = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    mask = (cv2.absdiff(a,b) > threshold).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_area
    keep[0] = False
    return keep[labels].astype(np.uint8)*255


def dense_flow(previous, current):
    a = cv2.cvtColor(previous, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    return cv2.calcOpticalFlowFarneback(a,b,None,.5,3,15,3,5,1.2,0)


def summarize_motion(mask, flow, delta_s):
    if mask.ndim != 2 or flow.shape != (*mask.shape,2) or not np.isfinite(delta_s) or delta_s <= 0 or not np.isfinite(mask).all() or not np.isfinite(flow).all():
        raise ValueError('Invalid motion data')
    moving = mask != 0
    return dict(moving_fraction=float(moving.mean()) if moving.size else 0., median_speed_px_s=float(np.median(np.linalg.norm(flow[moving],axis=1))/delta_s) if moving.any() else 0.)
