import numpy as np

BIN_LABELS = ["2", "3", "4", "5", "6", "7-8", "9-10", "11-14", "15-18",
              "19-24", "25-29", "30-39", "40-49", ">50"]

TIME_16H_INDEX = 3


def bin_at_16h(O_trajectory, time_index=TIME_16H_INDEX):
    c = O_trajectory[time_index, :]
    return np.array([
        c[1], c[2], c[3], c[4], c[5],
        c[6] + c[7],
        c[8] + c[9],
        np.sum(c[10:14]),
        np.sum(c[14:18]),
        np.sum(c[18:24]),
        np.sum(c[24:29]),
        np.sum(c[29:39]),
        np.sum(c[39:49]),
        c[49],
    ])
