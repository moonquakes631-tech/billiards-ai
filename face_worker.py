"""Run MediaPipe Face Landmarker on the selected player's local video crops."""
import json
from pathlib import Path
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import vision


FACE = Path(__file__).resolve().parent / 'tools/mediapipe/face_landmarker.task'
KEYPOINTS = {'chin': 152, 'center': 1}


def main():
    options = vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_buffer=FACE.read_bytes()),
        running_mode=vision.RunningMode.IMAGE, num_faces=4,
        min_face_detection_confidence=.55, min_face_presence_confidence=.55,
        min_tracking_confidence=.55,
    )
    with vision.FaceLandmarker.create_from_options(options) as detector:
        if sys.argv[1] == '--check':
            return
        directory = Path(sys.argv[1])
        samples = json.loads((directory / 'frames.json').read_text(encoding='utf-8'))
        output = []
        for number, time_s in samples:
            frame = cv2.imdecode(np.fromfile(directory / f'{number}.jpg', np.uint8), cv2.IMREAD_COLOR)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            faces = []
            for landmarks in result.face_landmarks:
                points = {name: [landmarks[index].x, landmarks[index].y, 1.]
                          for name, index in KEYPOINTS.items()}
                faces.append(points)
            output.append([number, faces])
        (directory / 'faces.json').write_text(json.dumps(output), encoding='utf-8')


if __name__ == '__main__':
    main()
