import tempfile
import unittest
import warnings
from pathlib import Path
from unittest.mock import patch

import numpy as np
import yaml

from tri_ct_tools.preprocess.scatter import (
    convert_name_to_scatter,
    find_full_scatter_dir,
    find_scatter_dir,
    scatter_correct,
)


class ScatterDirectoryTests(unittest.TestCase):
    def test_scatter_name_is_appended_to_experiment_name(self):
        self.assertEqual(
            convert_name_to_scatter("sample_Full", "S12D3"),
            "sample_Full_Scatter_S12D3",
        )

    def test_find_scatter_dir_accepts_current_and_legacy_name_orders(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            current = root / "sample_Full_Scatter_S12D3"
            current.mkdir()
            self.assertEqual(find_scatter_dir(root, "sample_Full", "S12D3"), current)

            current.rmdir()
            legacy = root / "sample_Scatter_S12D3_Full"
            legacy.mkdir()
            self.assertEqual(find_scatter_dir(root, "sample_Full", "S12D3"), legacy)

    def test_find_full_scatter_dir_returns_none_when_ambiguous(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            (root / "sample_Full_Scatter_S12D3").mkdir()
            (root / "other_Full_Scatter_S12D3").mkdir()
            self.assertIsNone(find_full_scatter_dir(root, "S12D3"))

    def test_find_full_scatter_dir_accepts_legacy_name_order(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            legacy = root / "sample_Scatter_S12D3_Full"
            legacy.mkdir()
            self.assertEqual(find_full_scatter_dir(root, "S12D3"), legacy)


class ScatterFallbackTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name) / "02_preprocessed"
        self.root.mkdir()
        (self.root / "sample_measurement").mkdir()
        self.full_scatter = self.root / "sample_Full_Scatter_S12D3"
        (self.full_scatter / "camera 1").mkdir(parents=True)

        self.config = Path(self.temp_dir.name) / "scatter.yaml"
        self.settings = {
            "roots": [str(self.root)],
            "cameras": [1],
            "scatter_IDs": ["S12D3"],
            "average": True,
            "correct_with_Full": True,
            "frames": {
                "measurement": {"start": 4, "stop": 5, "step": 1},
                "full": {"start": 8, "stop": 10, "step": 1},
                "empty": {"start": 0, "stop": 1, "step": 1},
                "dark": {"start": 0, "stop": 1, "step": 1},
                "scatter": {"start": 0, "stop": 1, "step": 1},
            },
            "img": {"height": 2, "width": 2},
        }
        self.write_config()

    def write_config(self):
        with self.config.open("w") as config_file:
            yaml.safe_dump(self.settings, config_file)

    @patch("tri_ct_tools.preprocess.scatter.write_mean_images")
    @patch("tri_ct_tools.preprocess.scatter.multicam_mean")
    @patch("tri_ct_tools.preprocess.scatter.singlecam_mean")
    def test_existing_measurement_scatter_takes_precedence(
        self, singlecam_mean, multicam_mean, _write_mean_images
    ):
        own_scatter = self.root / "sample_measurement_Scatter_S12D3"
        (own_scatter / "camera 1").mkdir(parents=True)
        singlecam_mean.return_value = np.zeros((2, 2))
        multicam_mean.return_value = np.zeros((1, 2, 2))

        scatter_correct(self.config)

        singlecam_mean.assert_called_once_with(
            own_scatter / "camera 1", range(4, 5, 1), (2, 2)
        )

    @patch("tri_ct_tools.preprocess.scatter.write_mean_images")
    @patch("tri_ct_tools.preprocess.scatter.multicam_mean")
    @patch("tri_ct_tools.preprocess.scatter.singlecam_mean")
    def test_enabled_flag_uses_full_scatter_and_full_frame_range(
        self, singlecam_mean, multicam_mean, _write_mean_images
    ):
        singlecam_mean.return_value = np.zeros((2, 2))
        multicam_mean.return_value = np.zeros((1, 2, 2))

        scatter_correct(self.config)

        singlecam_mean.assert_called_once_with(
            self.full_scatter / "camera 1", range(8, 10, 1), (2, 2)
        )
        multicam_mean.assert_called_once()

    @patch("tri_ct_tools.preprocess.scatter.multicam_mean")
    @patch("tri_ct_tools.preprocess.scatter.singlecam_mean")
    def test_disabled_flag_warns_and_skips(self, singlecam_mean, multicam_mean):
        self.settings["correct_with_Full"] = False
        self.write_config()

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            scatter_correct(self.config)

        self.assertTrue(any("scatter measurements missing" in str(w.message) for w in caught))
        singlecam_mean.assert_not_called()
        multicam_mean.assert_not_called()


if __name__ == "__main__":
    unittest.main()
