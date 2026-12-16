import unittest
from types import SimpleNamespace

import numpy as np
import pandas as pd

from face_analysis import FaceSelection, chin_alignment, chin_summary, select_player


class PoseTest(unittest.TestCase):
    def setUp(self):
        self.video = SimpleNamespace(width=1000, height=1000, times=np.arange(21) / 30)

    def person(self, x):
        return {'chin': [x, .44], 'center': [x, .4]}

    def test_detector_order_does_not_change_player(self):
        poses = [(0, [self.person(.2), self.person(.7)]),
                 (1, [self.person(.7), self.person(.21)])]
        result = select_player(poses, self.video, FaceSelection(0, (200, 400)))
        self.assertEqual(list(result), [0, 1])
        self.assertEqual(result[1]['chin'], (210, 440))

    def test_ambiguous_seed_is_rejected(self):
        poses = [(0, [self.person(.19), self.person(.21)])]
        with self.assertRaises(ValueError):
            select_player(poses, self.video, FaceSelection(0, (200, 400)))

    def test_no_reacquisition_after_long_gap(self):
        poses = [(0, [self.person(.2)]), (12, [self.person(.2)])]
        self.assertEqual(list(select_player(poses, self.video, FaceSelection(0, (200, 400)))), [0])

    def test_chin_uses_extension_of_shaft(self):
        self.assertEqual(chin_alignment((7, 1), (10, 5), (10, 15)), (3., (10, 1)))
        distance, foot = chin_alignment((6, 0), (0, 0), (2, 2))
        self.assertAlmostEqual(distance, np.sqrt(18))
        self.assertEqual(foot, (3, 3))

    def test_chin_measure_requires_coverage(self):
        df = pd.DataFrame({'phase': ['before'] * 10 + ['after'],
                           'chin_to_cue_px': [1, 2, 3, 4, 5] + [np.nan] * 5 + [100]})
        self.assertEqual(chin_summary(df), (None, 5, 10))
        df.loc[5, 'chin_to_cue_px'] = 6
        self.assertEqual(chin_summary(df), (3.5, 6, 10))
