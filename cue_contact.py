"""Suggest the last stationary cue-ball frame in a single-shot frontal clip."""
import cv2
import numpy as np


def read_ball_region(path, video, start, stop, shaft_end, axis, normal, short_side, *, color=False):
    corners = np.asarray([
        shaft_end + ahead * axis + side * normal
        for ahead in (-.05 * short_side, .27 * short_side)
        for side in (-.108 * short_side, .108 * short_side)
    ])
    origin = np.maximum(0, np.floor(corners.min(axis=0))).astype(int)
    end = np.minimum((video.width, video.height), np.ceil(corners.max(axis=0))).astype(int)
    x, y = origin
    right, bottom = end
    if right - x < 24 or bottom - y < 24:
        raise ValueError("杆身指向的区域靠近画面边缘，请手动标记触球帧。")

    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    frames = []
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(start))
        for _ in range(start, stop):
            ok, frame = capture.read()
            if not ok:
                break
            region = frame[y:bottom, x:right]
            if color:
                frames.append(region.copy())
            else:
                gray = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
                frames.append(cv2.GaussianBlur(gray, (3, 3), .6))
    finally:
        capture.release()
    return frames, origin


def ball_candidates(frames, references, shaft_end, axis, normal, short_side, *, limit=5):
    shape = np.asarray(frames[0].shape[::-1])
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    rays = np.column_stack((np.cos(angles), np.sin(angles)))
    lower = rays @ axis >= 0
    candidates = []
    for reference in references:
        gray = frames[reference]
        circles = cv2.HoughCircles(
            cv2.GaussianBlur(gray, (5, 5), 1.1), cv2.HOUGH_GRADIENT, 1.0,
            max(9, short_side * .008), param1=80, param2=19,
            minRadius=max(4, int(short_side * .010)), maxRadius=max(6, int(short_side * .050)),
        )
        if circles is None:
            continue
        for x, y, radius in circles[0]:
            center = np.array([x, y])
            advance = float((center - shaft_end) @ axis)
            lateral = abs(float((center - shaft_end) @ normal))
            if not max(9, .65 * radius) < advance < short_side * .22:
                continue
            if lateral > max(17, 1.55 * radius):
                continue
            samples = np.rint(center + radius * np.array([.85, 1.17])[:, None, None] * rays).astype(int)
            if (samples < 0).any() or (samples >= shape).any():
                continue
            tones = gray[samples[:, :, 1], samples[:, :, 0]].astype(float)
            edge = abs(tones[0] - tones[1])
            score = (.75 * np.minimum(edge[lower], 85).mean()
                     + .25 * np.minimum(edge[~lower], 70).mean()
                     - .38 * lateral - .05 * advance)
            if score >= 18:
                candidates.append((float(score), int(reference), center, float(radius)))

    selected = []
    for item in sorted(candidates, key=lambda item: item[0], reverse=True):
        _, _, center, radius = item
        if any(np.linalg.norm(center - previous) < .45 * radius
               and abs(radius - old_radius) < .25 * radius for _, _, previous, old_radius in selected):
            continue
        selected.append(item)
        if len(selected) == limit:
            break
    return selected


def fit_silhouette(lab, center, radius, axis, normal, rays):
    """Fit both visible flanks of the ball, away from the cue and contact shadow."""
    shifts = np.array([-3., 0., 3.])
    centers = np.asarray([center + dx * normal + dy * axis for dx in shifts for dy in shifts])
    sizes = np.arange(max(4., radius - 5.), radius + 6., 1.)
    rings = sizes[:, None] * np.array([.86, 1.15, 1.66])[None, :]
    positions = centers[:, None, None, None, :] + rings[None, :, :, None, None] * rays
    height, width = lab.shape[:2]
    in_view = ((positions >= 0) & (positions < [width - 1, height - 1])).all(axis=(2, 4))
    flat = positions.reshape(-1, len(rays), 2).astype(np.float32)
    colors = cv2.remap(lab, flat[:, :, 0], flat[:, :, 1], cv2.INTER_LINEAR)
    inner, outer, background = colors.reshape(*positions.shape[:4], 3).transpose(2, 0, 1, 3, 4)
    weights = np.array([.32, 1., 1.])
    inner_dist = np.linalg.norm((inner - background) * weights, axis=-1)
    outer_dist = np.linalg.norm((outer - background) * weights, axis=-1)
    change = inner_dist - outer_dist
    edge = in_view & (outer_dist < 24) & (change >= 9)
    halves = np.array_split(edge, 2, axis=-1)
    valid = (halves[0].mean(axis=-1) >= .50) & (halves[1].mean(axis=-1) >= .50)
    strength = edge.mean(axis=-1) + .012 * np.mean(np.where(edge, np.minimum(change, 55), 0), axis=-1)
    if not valid.any():
        return None
    strength[~valid] = -1
    location, size = np.unravel_index(int(strength.argmax()), strength.shape)
    return float(strength[location, size]), centers[location], float(sizes[size])


def estimate_ball_diameter(path, video, seed, points):
    """Measure a stable ball silhouette near the cue at the confirmed contact."""
    first, tip = sorted(np.asarray(points, dtype=float), key=lambda point: (point[1], point[0]))
    axis = tip - first
    length = float(np.linalg.norm(axis))
    if length < 16:
        return None, 0, 9
    axis /= length
    normal = np.array([axis[1], -axis[0]])
    scale = min(video.width, video.height)
    span = max(4, round(video.fps * .24))
    start, stop = max(0, seed - span), min(len(video.times), seed + 1)
    colors, origin = read_ball_region(path, video, start, stop, tip, axis, normal, scale, color=True)
    if len(colors) < 4:
        return None, 0, len(colors)
    gray = [cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (3, 3), .6)
            for frame in colors]
    references = np.unique(np.rint(np.linspace(0, len(gray) - 1, 9)).astype(int))
    flank = np.linspace(.72, 1.70, 9)
    angles = np.concatenate((-flank, flank))
    rays = np.cos(angles)[:, None] * axis + np.sin(angles)[:, None] * normal
    clusters = []
    for reference in references:
        lab = cv2.cvtColor(colors[reference], cv2.COLOR_BGR2LAB).astype(np.float32)
        candidates = ball_candidates(gray, [int(reference)], tip - origin, axis, normal,
                                     scale, limit=12)
        qualified = []
        for _, _, center, radius in candidates:
            rim = fit_silhouette(lab, center, radius, axis, normal, rays)
            if rim is not None:
                support, refined_center, refined_radius = rim
                qualified.append((support, int(reference), refined_center, refined_radius))
        for candidate in sorted(qualified, key=lambda item: item[0], reverse=True):
            _, number, center, radius = candidate
            matches = []
            for cluster in clusters:
                old_center = np.median([item[2] for item in cluster], axis=0)
                old_radius = np.median([item[3] for item in cluster])
                distance = np.linalg.norm(center - old_center)
                if distance <= .50 * old_radius and abs(radius - old_radius) <= .20 * old_radius:
                    matches.append((distance, cluster))
            if not matches:
                clusters.append([candidate])
            else:
                cluster = min(matches, key=lambda item: item[0])[1]
                if not any(item[1] == number for item in cluster):
                    cluster.append(candidate)

    plausible = []
    for cluster in clusters:
        if len(cluster) < 4:
            continue
        center = np.median([item[2] for item in cluster], axis=0)
        radii = np.asarray([item[3] for item in cluster])
        radius = float(np.median(radii))
        ahead = (center - (tip - origin)) @ axis
        side = abs((center - (tip - origin)) @ normal)
        if (radius < .018 * scale or ahead < .8 * radius or side > radius
                or np.median(abs(radii - radius)) > .12 * radius):
            continue
        # Prefer the nearby ball backed by the strongest, most repeatable full rim.
        support = float(np.median([item[0] for item in cluster]))
        cost = (ahead + side) / scale - .12 * support - .06 * len(cluster) / len(references)
        plausible.append((cost, radius, len(cluster)))
    if not plausible:
        return None, 0, len(references)
    _, radius, coverage = min(plausible)
    return 2 * radius, coverage, len(references)


def refine_peak(before, peak, after):
    curvature = before - 2 * peak + after
    return float(np.clip(.5 * (before - after) / curvature, -.5, .5)) if curvature < -1e-6 else 0.


def track_ball(frames, reference, center, radius):
    cx, cy = np.rint(center).astype(int)
    half_width = max(4, int(.94 * radius))
    above, below = max(3, int(.2 * radius)), int(1.18 * radius)
    reach = max(15, int(1.95 * radius))
    height, width = frames[0].shape
    if cx - half_width < 0 or cy - above < 0 or cx + half_width >= width or cy + below >= height:
        return None
    # The lower part of the ball is less likely to overlap the cue or the bridge hand.
    template = frames[reference][cy - above:cy + below + 1, cx - half_width:cx + half_width + 1]
    if template.std() < 8:
        return None
    left, top = max(0, cx - half_width - reach), max(0, cy - above - reach)
    right, bottom = min(width, cx + half_width + reach + 1), min(height, cy + below + reach + 1)
    track = []
    for frame in frames:
        match = cv2.matchTemplate(frame[top:bottom, left:right], template, cv2.TM_CCOEFF_NORMED)
        _, quality, _, (x, y) = cv2.minMaxLoc(match)
        dx = refine_peak(match[y, x-1], quality, match[y, x+1]) if 0 < x < match.shape[1]-1 else 0.
        dy = refine_peak(match[y-1, x], quality, match[y+1, x]) if 0 < y < match.shape[0]-1 else 0.
        track.append((left + x + half_width + dx, top + y + above + dy, quality))
    return np.asarray(track)


def background_motion(before, after, center, radius, axis, normal):
    y, x = np.indices(before.shape)
    rx, ry = x - center[0], y - center[1]
    advance = rx * axis[0] + ry * axis[1]
    lateral = abs(rx * normal[0] + ry * normal[1])
    mask = ((rx**2 + ry**2 > (1.8 * radius)**2)
            & ((advance > 0) | (lateral > 2.2 * radius))).astype(np.uint8) * 255
    features = cv2.goodFeaturesToTrack(before, 45, .012, 6, mask=mask)
    if features is None or len(features) < 5:
        return 0.
    moved, valid, error = cv2.calcOpticalFlowPyrLK(before, after, features, None, winSize=(17, 17))
    if moved is None or valid is None or error is None:
        return 0.
    usable = (valid.ravel() == 1) & (error.ravel() < 16)
    if usable.sum() < 5:
        return 0.
    flow = moved[usable, 0] - features[usable, 0]
    median = np.median(flow, axis=0)
    if np.median(np.linalg.norm(flow - median, axis=1)) > 1.0:
        return 0.
    return float(median @ axis)


def first_motion(frames, track, radius, axis, normal, fps):
    forward = track[:, :2] @ axis
    steps = np.diff(forward, prepend=forward[0])
    quality = track[:, 2]
    rest = max(4, min(14, round(fps * .12)))
    follow = max(3, min(7, round(fps * .09)))
    for index in range(rest + 1, len(track) - 2):
        recent = steps[index - rest:index]
        drift = float(np.median(recent))
        noise = float(np.median(abs(recent - drift)))
        threshold = max(.65, .024 * radius, 4 * noise)
        if (abs(drift) > max(.85, .035 * radius)
                or np.count_nonzero(quality[index - rest:index] >= .80) < rest - 1
                or np.percentile(abs(recent - drift), 85) > max(1.25, .05 * radius)
                or quality[index] < .70 or steps[index] - drift < threshold):
            continue
        last = min(len(track), index + follow)
        continuing = steps[index:last] - drift
        reliable = (continuing >= .55 * threshold) & (quality[index:last] >= .60)
        if not reliable[1:].any():
            continue
        confirmation = index + int(np.flatnonzero(reliable)[-1])
        distance = forward[confirmation] - forward[index - 1] - drift * (confirmation - index + 1)
        if distance < max(3.5, .22 * radius):
            continue
        shift = background_motion(frames[index - 1], frames[confirmation], track[index - 1, :2],
                                  radius, axis, normal)
        if distance - max(0., shift) < max(3., .19 * radius):
            continue
        return index
    return None


def suggest_contact(path, video, seed, points):
    first, shaft_end = sorted(np.asarray(points, dtype=float), key=lambda item: (item[1], item[0]))
    axis = shaft_end - first
    length = np.linalg.norm(axis)
    if length < 16:
        raise ValueError("请先在同一段清晰杆身上标记两个位置。")
    axis /= length
    normal = np.array([axis[1], -axis[0]])
    short_side = min(video.width, video.height)
    seed_time = video.times[seed]
    sample_times = seed_time + np.array([-2.2, -.95, -.55, -.30, -.12, 0., .35, 1.1])
    reference_frames = np.searchsorted(video.times, sample_times)
    # Near the shaft mark, there is less footage to decode and fewer unrelated movements.
    windows = [tuple(np.searchsorted(video.times, (seed_time - seconds, seed_time + seconds)))
               for seconds in (1.4, 8.)]
    for start, stop in dict.fromkeys(windows):
        frames, origin = read_ball_region(path, video, start, stop, shaft_end, axis, normal, short_side)
        if len(frames) < 8:
            continue
        references = np.unique(np.clip(reference_frames - start, 0, len(frames) - 1))
        candidates = ball_candidates(frames, references, shaft_end - origin, axis, normal, short_side)
        for _, reference, center, radius in candidates:
            track = track_ball(frames, reference, center, radius)
            if track is not None:
                moving = first_motion(frames, track, radius, axis, normal, video.fps)
                if moving is not None:
                    return int(start + moving - 1)
    if len(frames) < 8:
        raise ValueError("母球前后的画面太少，请手动标记触球帧。")
    raise ValueError("未找到足够清晰的母球起动。可在靠近击球的清晰帧重标杆身，或逐帧手动确认。")
