import unittest

from scoring import band_score, score_front, STRAIGHTNESS_BANDS, CHIN_ALIGNMENT_BANDS


class ScoringTest(unittest.TestCase):
    def test_provisional_threshold_boundaries(self):
        self.assertEqual([band_score(x, STRAIGHTNESS_BANDS) for x in (.05, .051, .10, .101, .20, .201, .35, .351, .50, .501)],
                         [5, 4, 4, 3, 3, 2, 2, 1, 1, 0])
        self.assertEqual([band_score(x, CHIN_ALIGNMENT_BANDS) for x in (.10, .101, .20, .201, .35, .351, .50, .501, .75, .751)],
                         [5, 4, 4, 3, 3, 2, 2, 1, 1, 0])

    def test_weighted_score_uses_80_20(self):
        result = score_front(15, 30, 100)
        self.assertEqual(result.stroke_points, 3)
        self.assertEqual(result.chin_points, 3)
        self.assertEqual(result.total, 60)

    def test_missing_measurement_never_becomes_zero_score(self):
        result = score_front(15, None, 100)
        self.assertEqual(result.stroke_points, 3)
        self.assertIsNone(result.chin_points)
        self.assertIsNone(result.total)

    def test_unreliable_ball_scale_disables_scores(self):
        result = score_front(0, 0, None)
        self.assertIsNone(result.stroke_points)
        self.assertIsNone(result.chin_points)
        self.assertIsNone(result.total)


if __name__ == '__main__':
    unittest.main()
