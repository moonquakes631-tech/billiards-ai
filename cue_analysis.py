"""Track the projected cue in a narrow strip anchored on a user-selected shaft."""
from dataclasses import dataclass
from pathlib import Path
import json
import subprocess

import cv2
import numpy as np
import pandas as pd

from cue_contact import estimate_ball_diameter
from face_analysis import FaceFrames, chin_alignment, draw_face

ROOT = Path(__file__).resolve().parent
FFMPEG = ROOT / "tools" / "ffmpeg" / "bin" / "ffmpeg.exe"
FFPROBE = FFMPEG.with_name("ffprobe.exe")
HIDDEN = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MIN_TRACKED_FRAMES = {"before": 5, "after": 3}
MIN_TRACKED_FRACTION = .6


@dataclass
class Video:
    times: np.ndarray
    fps: float
    width: int
    height: int
    timing: str


def checked_command(args, timeout=90):
    try:
        return subprocess.run(
            [str(value) for value in args], capture_output=True, check=True,
            timeout=timeout, creationflags=HIDDEN,
        ).stdout
    except FileNotFoundError as error:
        raise ValueError("找不到项目内的 FFmpeg 或 ffprobe。") from error
    except subprocess.TimeoutExpired as error:
        raise ValueError("读取或编码超时。请先裁剪成一段单杆视频。") from error
    except subprocess.CalledProcessError as error:
        message = error.stderr.decode(errors="replace").strip()
        raise ValueError(message[-500:] or "视频处理失败。") from error


def inspect(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok or not np.isfinite(fps) or fps <= 0:
        raise ValueError("OpenCV 无法解码这段视频。请尝试 MP4 或 MOV 原文件。")
    records = json.loads(checked_command([
        FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
        "frame=best_effort_timestamp_time", "-of", "json", path,
    ])).get("frames", [])
    measured = np.asarray([float(record.get("best_effort_timestamp_time", "nan"))
                           for record in records])
    if len(measured) >= 2 and (count <= 0 or len(measured) == count) and (
        np.isfinite(measured).all() and (np.diff(measured) > 0).all()
    ):
        times = measured - measured[0]
        timing = "原始帧时间戳"
    else:
        times = np.arange(max(count, len(measured))) / fps
        timing = "按视频帧率估算"
    if len(times) < 3:
        raise ValueError("视频至少需要三帧。")
    height, width = frame.shape[:2]
    return Video(times, fps, width, height, timing)


def read_frame(path, number):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        if number:
            capture.set(cv2.CAP_PROP_POS_FRAMES, int(number))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        raise ValueError(f"无法读取第 {number + 1} 帧。")
    return frame


@dataclass
class Detection:
    offset: float
    tilt: float
    strength: float
    low: int
    high: int


class CueTracker:
    def __init__(self, frame, points, search):
        p, q = sorted(np.asarray(points, dtype=float), key=lambda point: (point[1], point[0]))
        length = np.linalg.norm(q - p)
        if length < 16:
            raise ValueError("请在杆身中线上点间隔更长的两点，至少相隔 16 个原视频像素。")
        self.center = (p + q) / 2
        self.axis = (q - p) / length
        self.normal = np.array([self.axis[1], -self.axis[0]])
        self.along = np.linspace(-length / 2, length / 2, min(121, round(length) + 1))
        self.row = np.arange(len(self.along))
        self.length = length
        self.search = max(8, int(search))
        self.band = self.search + 27
        self.columns = np.arange(-self.band, self.band + 1)
        coordinates = (self.center + self.along[:, None, None] * self.axis
                       + self.columns[None, :, None] * self.normal)
        self.map_x = coordinates[:, :, 0].astype(np.float32)
        self.map_y = coordinates[:, :, 1].astype(np.float32)
        self.in_view = ((self.map_x >= 1) & (self.map_x < frame.shape[1] - 1)
                        & (self.map_y >= 1) & (self.map_y < frame.shape[0] - 1))
        strip = self.strip(frame)
        self.color = np.median(strip[:, self.band - 1:self.band + 2], axis=(0, 1))
        reference = self.similarity(strip)
        profile = np.median(reference[len(self.row)//6:-len(self.row)//6], axis=0)
        profile_center = float(profile[self.band])
        base = float(np.percentile(profile[self.band - 18:self.band + 19], 22))
        edge_level = max(.43, base + .57 * (profile_center - base))
        side_widths = []
        for sign in (-1, 1):
            side = profile[self.band + sign * np.arange(1, 17)]
            crossings = np.flatnonzero(side < edge_level)
            side_widths.append(int(crossings[0] + 1) if len(crossings) else 11)
        self.radius = int(np.clip(round(sum(side_widths) / 2), 2, 12))
        self.offsets = np.arange(-self.search, self.search + 1)
        max_tilt = min(19, max(5, round(length * .24)))
        self.tilts = np.arange(-max_tilt, max_tilt + 1)
        tilt_offsets = np.rint(self.along[:, None] / length * self.tilts).astype(int)
        self.lookup = self.band + tilt_offsets[:, :, None] + self.offsets
        self.local = self.detect(frame, initial=True)
        if self.local is None:
            raise ValueError("选中的两点附近没有找到足够清楚的杆身。请在清晰帧重选杆身中线。")

    def strip(self, frame):
        rectified = cv2.remap(frame, self.map_x, self.map_y, cv2.INTER_LINEAR)
        return cv2.cvtColor(rectified, cv2.COLOR_BGR2LAB).astype(np.float32)

    def similarity(self, strip):
        scaled = (strip - self.color) / np.array([38, 13, 20], np.float32)
        return np.exp(-.5 * np.sum(scaled * scaled, axis=2)) * self.in_view

    def detect(self, frame, prior=0., initial=False):
        similarity = self.similarity(self.strip(frame))
        core_size = max(1, self.radius // 2)
        core = cv2.blur(similarity, (2 * core_size + 1, 1))
        flank = self.radius + 2
        # Paired flanks distinguish a narrow shaft from a broad patch of similar color.
        contrast_left = core - np.roll(similarity, flank, axis=1)
        contrast_right = core - np.roll(similarity, -flank, axis=1)
        both = np.clip(np.minimum(contrast_left, contrast_right), 0, 1)
        either = np.clip(np.maximum(contrast_left, contrast_right), 0, 1)
        evidence = core * (.17 + .56 * both + .27 * either)
        along_line = evidence[self.row[:, None, None], self.lookup]
        raw_scores = along_line.mean(axis=0)
        allowed = min(self.search, max(3, self.radius)) if initial else self.search
        scores = raw_scores - .0016 * abs(self.offsets - prior) - .0015 * abs(self.tilts[:, None])
        scores[:, abs(self.offsets) > allowed] = -1
        theta, shift = np.unravel_index(scores.argmax(), scores.shape)
        row_evidence = along_line[:, theta, shift]
        observed = (row_evidence > .28) & (core[self.row, self.lookup[:, theta, shift]] > .55)
        valid = np.flatnonzero(observed)
        mid = len(self.row) // 2
        mid_width = max(3, len(self.row) // 13)
        score_floor = .255 if initial else max(.24, self.local.strength * .56)
        if (raw_scores[theta, shift] < score_floor
                or len(valid) < len(self.row) * .45
                or observed[mid - mid_width:mid + mid_width + 1].mean() < .48
                or valid[0] > mid - len(self.row) * .19
                or valid[-1] < mid + len(self.row) * .19
                or (not initial and abs(self.offsets[shift]) == self.search)):
            return None
        offset = float(self.offsets[shift])
        if 0 < shift < len(self.offsets) - 1:
            left, peak, right = scores[theta, shift - 1:shift + 2]
            curve = left - 2 * peak + right
            if curve < -1e-5:
                offset += float(np.clip(.5 * (left - right) / curve, -.5, .5))
        return Detection(offset, float(self.tilts[theta]), float(raw_scores[theta, shift]),
                         int(valid[0]), int(valid[-1]))

    def point(self, along, offset=0.):
        return self.center + along * self.axis + offset * self.normal

    def endpoints(self, hit):
        start, end = self.along[[hit.low, hit.high]]
        return [self.point(t, hit.offset + hit.tilt * t / self.length) for t in (start, end)]


def summarize(data):
    result = {}
    for phase in ("before", "after"):
        segment = data[data.phase == phase]
        values = segment.offset_px.dropna()
        total = len(segment)
        usable = int(segment.tracked.sum())
        measure = None
        if (total and len(values) >= MIN_TRACKED_FRAMES[phase]
                and len(values) / total >= MIN_TRACKED_FRACTION):
            if phase == "before":
                lo, hi = np.percentile(values, [5, 95])
                measure = float(hi - lo)
            else:
                measure = float(np.percentile(np.abs(values), 95))
        result[phase] = (measure, usable, total)
    return result


def analyse(path, video, contact, seed_frame, points, before, after, search, destination, face_selection=None):
    times = video.times - video.times[contact]
    lo, hi = np.searchsorted(times, [-before, after], side="left")
    tracker = CueTracker(read_frame(path, seed_frame), points, search)
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    hits = {}
    face_warning = None
    faces = {}
    face_landmarks = {}
    face_dir = Path(destination).parent / 'face-input'
    if face_selection is not None:
        face_dir.mkdir(exist_ok=True)
    face_frames = FaceFrames(face_dir, face_selection) if face_selection is not None else None
    prior = tracker.local.offset
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(lo))
        for frame_number in range(lo, hi):
            ok, frame = capture.read()
            if not ok:
                break
            if face_frames is not None:
                try:
                    face_frames.append(frame, frame_number, video.times[frame_number])
                except (OSError, ValueError, cv2.error):
                    face_warning = '无法准备面部识别输入帧，已保留球杆分析。'
                    face_frames = None
            hit = tracker.local if frame_number == seed_frame else tracker.detect(frame, prior)
            if hit is not None:
                hits[frame_number] = hit
                prior = hit.offset
            else:
                prior *= .86
    finally:
        capture.release()
    if face_frames is not None:
        try:
            face_landmarks = face_frames.measure(video, face_selection)
        except ValueError as error:
            face_warning = str(error)

    offsets = [hit.offset for number, hit in hits.items() if lo <= number < contact]
    has_reference = (len(offsets) >= MIN_TRACKED_FRAMES["before"]
                     and len(offsets) >= MIN_TRACKED_FRACTION * (contact - lo))
    baseline = float(np.median(offsets)) if has_reference else None
    rows = []
    for number in range(lo, hi):
        hit = hits.get(number)
        rows.append({
            "frame": number + 1, "time_s": times[number],
            "phase": "before" if number < contact else "after" if number > contact else "contact",
            "tracked": hit is not None,
            "offset_px": hit.offset - baseline if hit is not None and baseline is not None else np.nan,
        })
        if face_selection is not None:
            face = face_landmarks.get(number, {})
            chin = face.get('chin')
            rows[-1]['chin_x_px'], rows[-1]['chin_y_px'] = chin if chin is not None else (np.nan, np.nan)
            alignment = chin_alignment(chin, *tracker.endpoints(hit)) if chin is not None and hit is not None else None
            rows[-1]['chin_to_cue_px'] = alignment[0] if alignment is not None else np.nan
            if chin is not None:
                faces[number] = (face, alignment[1] if alignment is not None else None)
    data = pd.DataFrame(rows)
    try:
        diameter, diameter_frames, diameter_total = estimate_ball_diameter(path, video, contact, points)
    except (ValueError, OSError, cv2.error):
        diameter, diameter_frames, diameter_total = None, 0, 9
    data['ball_diameter_px'] = diameter if diameter is not None else np.nan
    data['offset_ball_diameters'] = data.offset_px / diameter if diameter is not None else np.nan
    if face_selection is not None:
        data['chin_to_cue_ball_diameters'] = data.chin_to_cue_px / diameter if diameter is not None else np.nan
    if face_selection is not None:
        data.attrs['face_warning'] = face_warning
    data.attrs['ball_diameter_px'] = diameter
    data.attrs['ball_diameter_frames'] = (diameter_frames, diameter_total)
    replay_timeline = write_overlay(path, video, tracker, baseline, hits, lo, hi, contact, destination, faces)
    return data, summarize(data), replay_timeline


def overlay(frame, tracker, hit, baseline, time_s, frame_number, is_contact):
    def coord(point):
        return tuple(np.rint(point).astype(int))

    # Draw only the observed part of the shaft and the fixed transverse measuring line.
    white = (235, 250, 252)
    green = (180, 240, 39)
    gold = (45, 200, 255)
    length = tracker.search + 4
    measure = [coord(tracker.point(0, offset)) for offset in (-length, length)]
    cv2.line(frame, *measure, white, 1, cv2.LINE_AA)
    if baseline is not None:
        cv2.circle(frame, coord(tracker.point(0, baseline)), 5, gold, 2, cv2.LINE_AA)
    if hit is not None:
        cue = [coord(point) for point in tracker.endpoints(hit)]
        cv2.line(frame, *cue, (21, 42, 42), 5, cv2.LINE_AA)
        cv2.line(frame, *cue, green, 2, cv2.LINE_AA)
        cv2.circle(frame, coord(tracker.point(0, hit.offset)), 4, green, -1, cv2.LINE_AA)
    status = "CONTACT | " if is_contact else ""
    if hit is None:
        status += "NO TRACK"
    elif baseline is not None:
        status += f"{hit.offset - baseline:+.1f} px"
    else:
        status += "NO REFERENCE"
    labels = (f"FRAME {frame_number + 1}    {time_s:+.3f} s", status)
    font_size = max(.47, frame.shape[1] / 1420)
    box_width = max(cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_size, 1)[0][0]
                    for text in labels) + 22
    cv2.rectangle(frame, (14, 14), (14 + box_width, 79), (19, 34, 32), -1)
    for i, label in enumerate(labels):
        color = gold if is_contact and i else green if hit is not None and i else white
        cv2.putText(frame, label, (25, 39 + 27 * i), cv2.FONT_HERSHEY_SIMPLEX,
                    font_size, color, 1, cv2.LINE_AA)


def replay_slots(video, lo, hi, contact):
    # Sample the source timeline onto a regular output timeline for browser playback.
    times = video.times[lo:hi]
    fps = min(120., video.fps)
    slot_times = np.arange(max(1, round((times[-1] - times[0]) * fps) + 1)) / fps + times[0]
    right = np.clip(np.searchsorted(times, slot_times), 0, len(times) - 1)
    left = np.maximum(0, right - 1)
    chosen = np.where(slot_times - times[left] < times[right] - slot_times, left, right)
    # Preserve an explicitly selected contact frame even on a variable-rate source.
    if lo <= contact < hi and contact - lo not in chosen:
        chosen[np.abs(slot_times - video.times[contact]).argmin()] = contact - lo
    return fps, np.sort(chosen)


def write_overlay(path, video, tracker, baseline, hits, lo, hi, contact, destination, faces=None):
    scale = min(1., 1920 / max(video.width, video.height))
    width, height = (max(2, int(dimension * scale) // 2 * 2)
                     for dimension in (video.width, video.height))
    fps, chosen = replay_slots(video, lo, hi, contact)
    copies = np.bincount(chosen, minlength=hi - lo)
    args = [
        str(FFMPEG), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
        "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", f"{fps:.6f}", "-i", "-",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(destination),
    ]
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(lo))
    try:
        with subprocess.Popen(args, stdin=subprocess.PIPE, stderr=subprocess.PIPE,
                              creationflags=HIDDEN) as encoder:
            try:
                for index, repeat in enumerate(copies):
                    ok, frame = capture.read()
                    if not ok:
                        raise ValueError(f"导出时无法读取第 {lo + index + 1} 帧。")
                    if repeat:
                        number = lo + index
                        overlay(frame, tracker, hits.get(number), baseline,
                                video.times[number] - video.times[contact], number, number == contact)
                        if faces and number in faces:
                            draw_face(frame, *faces[number])
                        payload = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA).tobytes()
                        for _ in range(repeat):
                            encoder.stdin.write(payload)
            except BrokenPipeError:
                pass
            finally:
                try:
                    encoder.stdin.close()
                except BrokenPipeError:
                    pass
            error = encoder.stderr.read().decode(errors="replace")
            if encoder.wait() != 0:
                raise ValueError(f"FFmpeg 导出失败。{error.strip()[-350:]}")
    finally:
        capture.release()
    return fps, chosen
