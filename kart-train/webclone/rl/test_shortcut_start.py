import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import shortcut_start
import virtual_walls


class ShortcutStartTests(unittest.TestCase):
    def test_base_track_strips_vw_suffix(self):
        self.assertEqual(shortcut_start.base_track("tw_korea_R02-vw-walls09"), "tw_korea_R02")
        self.assertEqual(shortcut_start.base_track("tw_korea_R02"), "tw_korea_R02")

    def test_real_w17_and_walls09_configs(self):
        vw = virtual_walls.load("tw_korea_R02-vw-walls09")
        ids = [w["id"] for w in vw["walls"]]
        self.assertNotIn("w17", ids)
        self.assertEqual(len(ids), 17)
        self.assertEqual(vw["name"], "walls09")
        self.assertEqual(vw["slug"], "walls09")
        self.assertTrue(all(not w.get("roll") for w in vw["walls"]))

        # Ensure walls08 is untouched with w17 still present
        vw8 = virtual_walls.load("tw_korea_R02-vw-walls08")
        self.assertIn("w17", [w["id"] for w in vw8["walls"]])

        cfg = shortcut_start.load_shortcut_start("tw_korea_R02-w17.json", expected_track="tw_korea_R02")
        cfg_vw = shortcut_start.load_shortcut_start("tw_korea_R02-w17.json", expected_track="tw_korea_R02-vw-walls09")
        self.assertEqual(cfg["track"], "tw_korea_R02")
        self.assertEqual(len(cfg["spawns"]), 2)
        self.assertEqual(cfg["spawns"], cfg_vw["spawns"])
        for s in cfg["spawns"]:
            self.assertEqual(s["boosters"], [1, 2])
            self.assertTrue(s["early_fail"])
            self.assertAlmostEqual(math.hypot(s["fwd"][0], s["fwd"][1]), 1.0, places=6)
            self.assertEqual(s["target_section"], -1)
            self.assertIsNotNone(s["target_pos"])
            # Elevated deck y=217.01 must pass, lower floor y=209.95 directly under target must NOT pass.
            tx, ty, tz = s["target_pos"]
            r = s["target_radius_m"]
            self.assertLessEqual(math.dist((372.0, 217.01, -385.0), (tx, ty, tz)), r)
            self.assertLessEqual(math.dist((365.0, 217.01, -385.0), (tx, ty, tz)), r)
            self.assertLessEqual(math.dist((379.0, 217.01, -385.0), (tx, ty, tz)), r)
            self.assertGreater(math.dist((372.0, 209.95, -385.0), (tx, ty, tz)), r)

        listed = shortcut_start.list_shortcut_starts("tw_korea_R02-vw-walls09")
        self.assertTrue(any(row["file"] == "tw_korea_R02-w17.json" and row["spawns"] == 2 for row in listed))
        self.assertEqual(shortcut_start.list_shortcut_starts("village_R01"), [])

    def test_traversal_and_validation(self):
        for bad in ("", "..", "../tw_korea_R02-w17.json", "..\\secret.json", "foo/../../bar.json"):
            with self.assertRaises((ValueError, FileNotFoundError)):
                shortcut_start.resolve_shortcut_start_path(bad)

        with self.assertRaises(ValueError):
            shortcut_start.load_shortcut_start("tw_korea_R02-w17.json", expected_track="village_R01")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "custom.json"
            p.write_text(json.dumps({
                "version": 1,
                "track": "demo_R01",
                "name": "yaw test",
                "spawns": [{
                    "pos": [1, 2, 3],
                    "yaw_deg": 90.0,
                    "speed_kmh": [240, 200],
                    "gauge": [0.9, 0.2],
                    "boosters": [5, -1],
                    "target_pos": None,
                }],
            }), "utf-8")
            cfg = shortcut_start.load_shortcut_start(str(p), expected_track="demo_R01-vw-test")
            s = cfg["spawns"][0]
            self.assertAlmostEqual(s["fwd"][0], 1.0, places=6)
            self.assertAlmostEqual(s["fwd"][1], 0.0, places=6)
            self.assertEqual(s["speed_kmh"], [200.0, 240.0])
            self.assertEqual(s["gauge"], [0.2, 0.9])
            self.assertEqual(s["boosters"], [0, shortcut_start.MAX_BOOSTER_SLOTS])
            self.assertIsNone(s["target_pos"])
            self.assertEqual(s["target_radius_m"], 0.0)

            bad_p = Path(tmp) / "bad_gauge.json"
            bad_p.write_text(json.dumps({
                "version": 1,
                "track": "demo_R01",
                "spawns": [{"pos": [0, 0, 0], "fwd": [0, 1], "gauge": [0.1, 1.5]}],
            }), "utf-8")
            with self.assertRaises(ValueError):
                shortcut_start.load_shortcut_start(str(bad_p))

    def test_packed_flat_layout_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_here, orig_dir = shortcut_start.HERE, shortcut_start.SHORTCUT_START_DIR
            shortcut_start.HERE = Path(tmp)
            shortcut_start.SHORTCUT_START_DIR = Path(tmp) / "shortcut-starts"
            try:
                p = Path(tmp) / "flat.json"
                p.write_text(json.dumps({
                    "version": 1,
                    "track": "demo_R01",
                    "spawns": [{"pos": [0, 0, 0], "fwd": [0, 1]}],
                }), "utf-8")
                self.assertEqual(shortcut_start.resolve_shortcut_start_path("flat.json"), p.resolve())
            finally:
                shortcut_start.HERE, shortcut_start.SHORTCUT_START_DIR = orig_here, orig_dir


if __name__ == "__main__":
    unittest.main()
