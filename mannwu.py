import numpy as np
from scipy.stats import mannwhitneyu

gammas_csf = np.loadtxt("bootstrap_csf.txt")
gammas_absent = np.loadtxt("bootstrap_absent.txt")

stat, p = mannwhitneyu(gammas_csf, gammas_absent)

with open("mannwhitney_result.txt", "w") as f:
    f.write("Mann-Whitney U stat: {}\n".format(stat))
    f.write("p-value: {}\n".format(p))