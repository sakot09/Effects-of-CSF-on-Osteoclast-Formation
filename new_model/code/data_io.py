import os

import numpy as np

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")

TIME_HOURS = np.array([0, 4, 8, 16, 24, 48, 72], dtype=float)


def _load_xy(filename, delimiter=","):
    arr = np.loadtxt(os.path.join(DATA_DIR, filename), delimiter=delimiter)
    return arr[:, 1]


def load_figure4_5(with_csf):
    suffix = "wCSF.csv" if with_csf else "noCSF.csv"
    y_total = _load_xy("F4" + suffix)
    y_nuclei = _load_xy("F5" + suffix)
    return TIME_HOURS, y_total, y_nuclei


def load_figure6(with_csf):
    filename = "F6WCSF.csv" if with_csf else "F6noCSF.csv"
    return _load_xy(filename, delimiter=None)
