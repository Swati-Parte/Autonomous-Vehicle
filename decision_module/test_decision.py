import unittest

from data_models import EnvironmentState
from decision_engine import make_decision


class DecisionEngineTests(unittest.TestCase):
    def test_hazard_means_stop(self):
        state = EnvironmentState(True, False, True, True, ["pedestrian"])
        self.assertEqual(make_decision(state).action, "STOP")

    def test_safe_lane_means_keep_lane(self):
        state = EnvironmentState(True, False, True, False, [])
        self.assertEqual(make_decision(state).action, "KEEP LANE")

    def test_clear_safe_road_means_move(self):
        state = EnvironmentState(False, True, True, False, [])
        self.assertEqual(make_decision(state).action, "MOVE")

    def test_unconfirmed_safe_path_means_stop(self):
        state = EnvironmentState(True, True, False, False, [])
        self.assertEqual(make_decision(state).action, "STOP")

    def test_unclear_road_means_stop(self):
        state = EnvironmentState(False, False, True, False, [])
        self.assertEqual(make_decision(state).action, "STOP")


if __name__ == "__main__":
    unittest.main()
