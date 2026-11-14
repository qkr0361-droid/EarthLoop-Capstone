"""Run: py -3.12 -m unittest discover -s tests -p test_box_transport.py
When run from the EarthLoop_Capstone directory.
"""
import unittest
from engine import plan_box_transfers


class BoxTransportTest(unittest.TestCase):
    def test_balanced(self):
        p = plan_box_transfers({'A': 1.8, 'B': -2.7, 'C': 0.9}, {'AB': 1, 'AC': 2, 'BC': 1}, 100)
        self.assertAlmostEqual(p['transported_l'], 2.7)
        self.assertAlmostEqual(p['unmet_l'], 0)
        self.assertAlmostEqual(p['unused_l'], 0)
        self.assertAlmostEqual(p['cost_krw'], 270)
        self.assertEqual({(r['출발'],r['도착']) for r in p['routes']}, {('A', 'B'),('C', 'B')})

    def test_shortage(self):
        p = plan_box_transfers({'A': 1, 'B': -3, 'C': 0}, {'AB': 1, 'AC': 1, 'BC': 1})
        self.assertAlmostEqual(p['transported_l'], 1)
        self.assertAlmostEqual(p['unmet_l'], 2)

    def test_minimum_distance(self):
        # The nearest source is selected when supply exceeds demand.
        p = plan_box_transfers({'A': 2, 'B': 1, 'C': -1}, {'AB': 1, 'AC': 5, 'BC': 1})
        self.assertEqual(len(p['routes']), 1)
        self.assertEqual(p['routes'][0]['출발'], 'B')
        self.assertAlmostEqual(p['weighted_distance_l_m'], 1)
        self.assertAlmostEqual(p['unused_l'], 2)

    def test_nothing_to_move(self):
        p = plan_box_transfers({'A': 0, 'B': 0, 'C': 0}, {'AB': 1, 'AC': 1, 'BC': 1})
        self.assertEqual(p['routes'], [])

    def test_negative_distance_rejected(self):
        with self.assertRaises(ValueError):
            plan_box_transfers({'A': 1, 'B': -1, 'C': 0}, {'AB': -1, 'AC': 1, 'BC': 1})


if __name__ == '__main__':
    unittest.main()
