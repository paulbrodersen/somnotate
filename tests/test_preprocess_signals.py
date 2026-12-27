"""Regression tests for sampling rates read from a spreadsheet."""

import runpy
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


pipeline = Path(__file__).resolve().parents[1] / 'example_pipeline'
sys.path.insert(0, str(pipeline))
try:
    script = runpy.run_path(str(pipeline / '01_preprocess_signals.py'))
finally:
    sys.path.pop(0)


class SamplingRateTests(unittest.TestCase):
    def test_numeric_column_types(self):
        column = 'sampling_frequency_in_hz'
        for dtype in ('int32', 'int64', 'float32', 'float64'):
            with self.subTest(dtype=dtype):
                data = pd.DataFrame({column: [250]}, dtype=dtype)
                script['check_dataframe'](data, [column], {column: (int, float)})

    def test_non_numeric_rates_are_rejected(self):
        column = 'sampling_frequency_in_hz'
        for value in ('250 Hz', True):
            with self.subTest(value=value):
                data = pd.DataFrame({column: [value]})
                with self.assertRaisesRegex(Exception, 'wrong data type'):
                    script['check_dataframe'](data, [column], {column: (int, float)})

    def test_float_rate_matches_integer_rate(self):
        signal = np.random.RandomState(0).normal(size=5000)
        expected = script['preprocess'](signal, 250)
        actual = script['preprocess'](signal, 250.0)
        for left, right in zip(expected, actual):
            np.testing.assert_allclose(left, right)

    def test_fractional_rate_with_a_whole_number_of_samples(self):
        signal = np.random.RandomState(0).normal(size=5010)
        time, frequencies, _ = script['preprocess'](signal, 250.5, 2)
        np.testing.assert_allclose(time, np.arange(1, 20, 2))
        np.testing.assert_allclose(frequencies[:3], [1., 1.5, 2.])

    def test_allow_roundoff_in_the_window_duration(self):
        signal = np.random.RandomState(0).normal(size=580)
        time, _, _ = script['preprocess'](signal, 100, 0.29)
        np.testing.assert_allclose(np.diff(time), 0.29)

    def test_invalid_windows(self):
        for rate, duration in [(250.5, 1), (0, 1), (250, -1), (np.nan, 1), (np.inf, 1),
                               (-250, -1), (250, 0)]:
            with self.subTest(rate=rate, duration=duration):
                with self.assertRaisesRegex(ValueError, 'window'):
                    script['preprocess'](np.zeros(1000), rate, duration)
