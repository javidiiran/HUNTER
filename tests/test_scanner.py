import unittest
import numpy as np
import pandas as pd
from scanner import crossed_up, crossed_down

class CrossTests(unittest.TestCase):
    def test_up(self):
        self.assertTrue(crossed_up(pd.Series([20,31]),pd.Series([25,25]),1))
    def test_down(self):
        self.assertTrue(crossed_down(pd.Series([31,20]),pd.Series([25,25]),1))
    def test_no_false_up(self):
        self.assertFalse(crossed_up(pd.Series([30,31]),pd.Series([25,25]),1))

if __name__ == "__main__":
    unittest.main()
