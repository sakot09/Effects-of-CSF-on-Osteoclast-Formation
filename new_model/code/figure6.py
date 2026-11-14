import numpy as np

# The 50th compartment represents the last observed tail bin (50 or more).
BIN_LABELS = ["2", "3", "4", "5", "6", "7-8", "9-10", "11-14", "15-18",
              "19-24", "25-29", "30-39", "40-49", "50+"]
TIME_16H_INDEX = 3


def bin_distribution(compartments):
    c = np.asarray(compartments)
    if c.shape != (50,):
        raise ValueError("Figure 6 binning requires 50 compartments")
    return np.array([
        c[1], c[2], c[3], c[4], c[5], c[6:8].sum(), c[8:10].sum(),
        c[10:14].sum(), c[14:18].sum(), c[18:24].sum(), c[24:29].sum(),
        c[29:39].sum(), c[39:49].sum(), c[49],
    ])


def bin_at_16h(O_trajectory, time_index=TIME_16H_INDEX):
    return bin_distribution(O_trajectory[time_index])
