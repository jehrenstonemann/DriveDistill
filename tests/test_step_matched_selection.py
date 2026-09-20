import json
import tempfile
import unittest
from pathlib import Path

from tools.select_step_matched_checkpoint import route_ids, screen_score


class StepMatchedSelectionTest(unittest.TestCase):
    def test_requires_three_distinct_screen_routes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            for route_id in (20920, 24785, 27529):
                (root / f"route_{route_id}.xml").touch()
            self.assertEqual(route_ids(root), ["20920", "24785", "27529"])
            (root / "route_100.xml").touch()
            with self.assertRaises(ValueError):
                route_ids(root)

    def test_scores_complete_outcomes_and_rejects_simulator_crashes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            route_id = "20920"
            result_path = (
                root / "step_1200" / "simlingo_student" / "bench2drive" /
                "1" / "res" / f"{route_id}_res.json"
            )
            result_path.parent.mkdir(parents=True)
            data = {"_checkpoint": {"progress": [1, 1], "records": [{
                "status": "Failed - Agent timed out",
                "scores": {"score_composed": 75.0},
            }]}}
            result_path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(screen_score(root, 1200, [1], [route_id]), 75.0)

            data["_checkpoint"]["records"][0]["status"] = "Failed - Simulation crashed"
            result_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                screen_score(root, 1200, [1], [route_id])


if __name__ == "__main__":
    unittest.main()
