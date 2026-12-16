import unittest
from pathlib import Path

from cue_analysis import inspect
from cue_contact import estimate_ball_diameter
from scoring import score_front


class BallDiameterTest(unittest.TestCase):
    def test_diameter_follows_visible_ball_rims(self):
        cases = (
            ("A003.mp4", 286, ((549, 887), (551, 933)), (46, 58)),
            ("A004.mp4", 123, ((538, 842), (535, 880)), (44, 58)),
            ("A007.mp4", 356, ((508, 866), (517, 914)), (44, 58)),
            ("微信正面.mp4", 177, ((377, 684), (376, 731)), (42, 51)),
        )
        samples = Path(__file__).resolve().parents[1] / "samples"
        for name, contact, points, (low, high) in cases:
            with self.subTest(clip=name):
                path = samples / name
                diameter, frames, _ = estimate_ball_diameter(path, inspect(path), contact, points)
                self.assertIsNotNone(diameter)
                self.assertGreaterEqual(frames, 4)
                self.assertTrue(low <= diameter <= high, (diameter, low, high))
                if name == "微信正面.mp4":
                    self.assertEqual(score_front(4.12, None, diameter).stroke_points, 4)
