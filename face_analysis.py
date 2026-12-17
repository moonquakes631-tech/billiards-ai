"""Associate MediaPipe face detections with the manually selected player."""
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
PYTHON = ROOT / '.venv-pose/Scripts/python.exe'
FACE_MODEL = ROOT / 'tools/mediapipe/face_landmarker.task'


@dataclass(frozen=True)
class FaceSelection:
    frame: int
    point: tuple
    manual: bool = False


def ready():
    return PYTHON.is_file() and FACE_MODEL.is_file()


class FaceFrames:
    def __init__(self, directory, selection):
        self.directory = Path(directory)
        self.selection = selection
        self.samples = []
        self.transform = None

    def append(self, frame, number, time_s):
        h, w = frame.shape[:2]
        unit = min(h, w)
        if self.selection is None:
            left, top, right, bottom = 0, 0, w, h
        else:
            x, y = self.selection.point
            if not self.selection.manual:
                y -= .035 * unit
            left, right = max(0, int(x - .24 * unit)), min(w, int(x + .24 * unit))
            top, bottom = max(0, int(y - .30 * unit)), min(h, int(y + .24 * unit))
        self.transform = np.array([(left / w, top / h), ((right - left) / w, (bottom - top) / h)])
        frame = frame[top:bottom, left:right]
        h, w = frame.shape[:2]
        scale = min(1., 960 / max(h, w))
        if scale < 1:
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            raise ValueError('面部分析无法生成输入帧。')
        jpeg.tofile(self.directory / f'{number}.jpg')
        self.samples.append([number, float(time_s)])

    def detect(self):
        (self.directory / 'frames.json').write_text(json.dumps(self.samples), encoding='utf-8')
        try:
            subprocess.run([str(PYTHON), '-B', str(ROOT / 'face_worker.py'), str(self.directory)],
                           check=True, capture_output=True, timeout=240,
                           creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except subprocess.TimeoutExpired as error:
            raise ValueError('面部识别超时，请缩短分析时窗。') from error
        except (OSError, subprocess.CalledProcessError) as error:
            raise ValueError('面部识别未能运行，请重新执行 setup_pose.ps1。') from error
        try:
            raw = json.loads((self.directory / 'faces.json').read_text(encoding='utf-8'))
        except (OSError, ValueError) as error:
            raise ValueError('未能读取面部识别结果。') from error
        if self.transform is not None:
            origin, extent = self.transform
            for sample in raw:
                for person in sample[1]:
                    for point in person.values():
                        point[:2] = (origin + np.asarray(point[:2]) * extent).tolist()
        return raw

    def measure(self, video, selection, shaft=None):
        raw = self.detect()
        if selection is None:
            selection = choose_chin(raw, video, shaft)
        selected = select_player(raw, video, selection)
        if selection.manual:
            selected[selection.frame]['chin'] = tuple(np.rint(selection.point).astype(int))
        return selected


def choose_chin(raw, video, shaft):
    size = np.array([video.width, video.height])
    unit = min(size)
    first, tip = sorted(np.asarray(shaft), key=lambda point: (point[1], point[0]))
    axis = (tip - first) / np.linalg.norm(tip - first)
    normal = np.array([axis[1], -axis[0]])
    candidates = []
    for number, people in raw:
        matches = []
        for person in people:
            chin = np.asarray(person['chin'][:2]) * size
            ahead = (first - chin) @ axis
            lateral = abs((first - chin) @ normal)
            if -.04 * unit <= ahead <= .24 * unit and lateral <= .075 * unit:
                matches.append((lateral + .25 * abs(ahead), chin))
        matches.sort(key=lambda item: item[0])
        if matches and (len(matches) == 1 or matches[1][0] - matches[0][0] > .025 * unit):
            cost, chin = matches[0]
            candidates.append((cost, number, tuple(chin.tolist())))
    if not candidates:
        raise ValueError('杆轴附近没有辨认出唯一的下巴。可在右侧选择「校正下巴」。')
    _, number, chin = min(candidates)
    return FaceSelection(number, chin)


def select_player(raw, video, selection):
    size = np.array([video.width, video.height])
    unit = min(size)
    detections = {number: people for number, people in raw}
    seed = selection.frame
    heads = []
    for face in detections.get(seed, []):
        chin = np.asarray(face['chin'][:2]) * size
        distance = np.linalg.norm(chin - selection.point)
        if distance <= .14 * unit:
            heads.append((distance, face))
    heads.sort(key=lambda item: item[0])
    if not heads or (len(heads) > 1 and heads[1][0] - heads[0][0] < .025 * unit):
        raise ValueError('选中的位置附近没有唯一可辨的脸部。请选一帧脸部清楚、与旁人分开的画面重新标记。')
    selected = {seed: heads[0][1]}
    # Match geometry, not detector list order. After a sustained loss, do not switch to a bystander.
    for direction in (-1, 1):
        last = seed
        for number in sorted((n for n in detections if (n - seed) * direction > 0), reverse=direction < 0):
            elapsed = abs(video.times[number] - video.times[last])
            if elapsed > .30:
                break
            previous = np.asarray([selected[last][name][:2] for name in ('center', 'chin')]) * size
            candidates = []
            for person in detections[number]:
                current = np.asarray([person[name][:2] for name in ('center', 'chin')]) * size
                distance = np.linalg.norm(current - previous, axis=1)
                if np.median(distance) <= (.035 + .32 * elapsed) * unit:
                    candidates.append((float(np.median(distance)), person))
            candidates.sort(key=lambda item: item[0])
            if candidates and (len(candidates) == 1 or candidates[1][0] - candidates[0][0] > .015 * unit):
                selected[number] = candidates[0][1]
                last = number
    result = {}
    for number, person in selected.items():
        point = lambda name: tuple(np.rint(np.asarray(person[name][:2]) * (size - 1)).astype(int))
        chin = point('chin')
        result[number] = {'chin': chin, 'center': point('center')}
    return result


def chin_summary(data):
    before = data[data.phase == 'before']
    values = before.chin_to_cue_px.dropna().abs()
    total, usable = len(before), len(values)
    return (float(values.median()) if usable >= 5 and usable >= .6 * total else None, usable, total)


def chin_alignment(chin, start, end):
    """Distance to the projected infinite shaft line and the foot of the perpendicular."""
    delta = np.asarray(end, dtype=float) - start
    squared = delta @ delta
    if squared <= 0:
        return None
    shift = np.asarray(chin, dtype=float) - start
    foot = np.asarray(start) + delta * (shift @ delta / squared)
    return float(np.linalg.norm(chin - foot)), tuple(np.rint(foot).astype(int))


def draw_chin(frame, chin, foot=None):
    if foot is not None:
        cv2.line(frame, chin, foot, (30, 180, 255), 3, cv2.LINE_AA)
        cv2.circle(frame, foot, 4, (30, 180, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, chin, 7, (30, 180, 255), -1, cv2.LINE_AA)


def draw_face(frame, face, foot=None):
    chin = face['chin']
    if chin is None:
        return
    if foot is not None:
        cv2.line(frame, chin, foot, (30, 180, 255), 2, cv2.LINE_AA)
        cv2.circle(frame, foot, 4, (30, 180, 255), -1, cv2.LINE_AA)
    cv2.circle(frame, chin, 7, (30, 180, 255), -1, cv2.LINE_AA)
