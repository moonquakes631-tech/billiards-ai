"""Conservative seed suggestions for a single frontal shot."""
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from cue_analysis import CueTracker, read_frame, ROOT
from cue_contact import suggest_contact
from face_analysis import FaceFrames, FaceSelection, choose_chin, ready


def face_samples(path, video, indices, hint):
    with TemporaryDirectory(prefix=".cue-probe-", dir=ROOT) as folder:
        frames = FaceFrames(folder, FaceSelection(indices[0], hint))
        for index in indices:
            frames.append(read_frame(path, index), index, video.times[index])
        return frames.detect()


def suggest_chin(path, video, contact, before, points):
    start = np.searchsorted(video.times, video.times[contact] - min(before, .42))
    mid = int((start + contact) // 2)
    indices = sorted({int(start), mid, (mid + contact) // 2, int(contact)})
    first, tip = sorted(np.asarray(points, dtype=float), key=lambda point: (point[1], point[0]))
    unit = min(video.width, video.height)
    hint = first - .07 * unit * (tip - first) / np.linalg.norm(tip - first)
    faces = face_samples(path, video, indices, hint)
    # Prefer a steady pre-contact view when it identifies the player unambiguously.
    try:
        return choose_chin([sample for sample in faces if sample[0] < contact], video, points)
    except ValueError:
        return choose_chin(faces, video, points)


def shaft_candidates(frame, chin):
    unit = min(frame.shape[:2])
    x, y = chin
    left, right = max(0, int(x - .085 * unit)), min(frame.shape[1], int(x + .085 * unit))
    top, bottom = max(0, int(y + .008 * unit)), min(frame.shape[0], int(y + .20 * unit))
    if right <= left or bottom <= top:
        return []
    hsv = cv2.cvtColor(frame[top:bottom, left:right], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (8, 25, 95), (43, 255, 255))
    candidates = []
    # Short overlapping bands separate the shaft from the connected bridge hand.
    for start in range(0, mask.shape[0] - 25, max(8, round(.017 * unit))):
        end = min(mask.shape[0], start + max(32, round(.064 * unit)))
        contours, _ = cv2.findContours(mask[start:end], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE,
                                       offset=(left, top + start))
        candidates.extend(shaft_segments(contours, chin, unit))
    if not candidates:
        candidates.extend(shaft_ridges(hsv, left, top, unit))
    return candidates


def shaft_ridges(hsv, left, top, unit):
    """Find narrow bright ridges when the wood mask joins the player's hand."""
    value = hsv[:, :, 2].astype(np.float32)
    warmth = (hsv[:, :, 0] >= 6) & (hsv[:, :, 0] <= 44) & (hsv[:, :, 1] >= 18)
    span = max(34, round(.046 * unit))
    flank = max(3, round(.008 * unit))
    border = flank + round(.23 * span) + 2
    x = np.arange(border, hsv.shape[1] - border)
    if not len(x):
        return []
    rows = np.arange(span)
    candidates = []
    for start in range(0, value.shape[0] - span + 1, max(7, span // 3)):
        y = rows[:, None] + start
        for slope in np.linspace(-.44, .44, 9):
            xc = x + np.rint((rows[:, None] - span // 2) * slope).astype(int)
            ridge = value[y, xc] - np.maximum(value[y, xc - flank], value[y, xc + flank])
            supported = (ridge >= 8) & warmth[y, xc]
            scores = np.clip(ridge, 0, 50).mean(axis=0) + 20 * supported.mean(axis=0)
            scores[supported.mean(axis=0) < .60] = -1
            best = int(scores.argmax())
            if scores[best] > 0:
                a, b = span // 6, span - span // 6 - 1
                points = [[int(xc[i, best]) + left, int(y[i, 0]) + top] for i in (a, b)]
                candidates.append((float(scores[best]), points))
    return candidates


def shaft_segments(contours, chin, unit):
    x, y = chin
    candidates = []
    for contour in contours:
        center, sides, angle = cv2.minAreaRect(contour)
        width, length = sorted(sides)
        if not .0015 * unit <= width <= .018 * unit or length < max(26, .027 * unit, 4 * width):
            continue
        if cv2.contourArea(contour) < .55 * width * length:
            continue
        angle = np.deg2rad(angle + (90 if sides[0] < sides[1] else 0))
        axis = np.array([np.cos(angle), np.sin(angle)])
        if abs(axis[1]) < .78:
            continue
        center = np.asarray(center)
        if abs(center[0] - x) > .055 * unit:
            continue
        points = (center + np.array([-.32, .32])[:, None] * length * axis).tolist()
        cost = length - 2 * abs(center[0] - x) - .25 * (center[1] - y)
        candidates.append((cost, points))
    return candidates


def suggest_shot(path, video):
    if not ready():
        raise ValueError("自动找杆需要本地面部模型定位球员。也可以手动标记杆身。")
    size = np.array([video.width, video.height])
    indices = sorted(set(np.linspace(0, len(video.times) - 1, min(11, len(video.times)), dtype=int).tolist()))
    candidates = []
    faces = face_samples(path, video, indices, (.5 * video.width, .46 * video.height))
    anchors = [(index, np.asarray(person['chin'][:2]) * size)
               for index, people in faces for person in people]
    for index, people in faces:
        frame = read_frame(path, index)
        chins = [np.asarray(person['chin'][:2]) * size for person in people]
        if not chins and anchors:
            chins = [min(anchors, key=lambda item: abs(item[0] - index))[1]]
        for chin in chins:
            candidates.extend((cost, index, points) for cost, points in shaft_candidates(frame, chin))
    tried = []
    for _, index, points in sorted(candidates, key=lambda item: item[0], reverse=True):
        midpoint = np.mean(points, axis=0)
        if any(np.linalg.norm(midpoint - point) < 15 for point in tried):
            continue
        tried.append(midpoint)
        try:
            CueTracker(read_frame(path, index), points, 24)
            contact = suggest_contact(path, video, index, points)
            if 0 < contact < len(video.times) - 1:
                return index, points, contact
        except (ValueError, cv2.error):
            pass
        if len(tried) == 3:
            break
    raise ValueError("没有找到同时通过杆身与母球起动检查的球杆。请在清晰画面标记两点后再自动分析。")
