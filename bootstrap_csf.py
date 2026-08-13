from scipy.optimize import dual_annealing, basinhopping
import numpy as np
from scipy.optimize import basinhopping
from model import solve_ivp_model
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt



osteo_present = np.loadtxt("F4wCSF.csv", delimiter= ",")

nuclei_present = np.loadtxt("F5wCSF.csv", delimiter= ",")

f6_present = np.loadtxt("F6WCSF.csv")

x = [0,4,8,16,24,48,72]

y_osteo_present = osteo_present[:, 1]

y_nuclei_present = nuclei_present[:, 1]


y_f6_present = f6_present[:,1]

def ssr(params, t, y_total, y_nuclei, y_f6):

    params = 10**params

    gamma = params[0]

    y0_full = np.full(50,1e-8)
    y0_full[:10] = params[1:]



    sol = solve_ivp_model(gamma, y0_full, t)

    solution = sol.y.T

    total = np.sum(solution, axis=1)
    mean_nuclei = np.sum((np.arange(1, 51) * solution), axis = 1) / total
    
    resid_osteo = (y_total - total)/y_total
    resid_nuclei = (y_nuclei - mean_nuclei)/y_nuclei

    compartments = solution[3,:]

    bins = [
        compartments[1],
        compartments[2],
        compartments[3],
        compartments[4],
        compartments[5],
        compartments[6] + compartments[7],
        compartments[8] + compartments[9],
        np.sum(compartments[10:14]),
        np.sum(compartments[14:18]),
        np.sum(compartments[18:24]),
        np.sum(compartments[24:29]),
        np.sum(compartments[29:39]),
        np.sum(compartments[39:49]),
        compartments[49]
    ]

    bins = np.array(bins)
    resid_f6 = (y_f6 - bins)/y_f6
    
    return np.sum(resid_osteo**2) + np.sum(resid_nuclei**2) + np.sum(resid_f6**2)




def bootstrap(y_osteo, y_nuclei, y_f6):
    gammas = []
    bounds = [(-10, 0)]
    bounds += [(-8, 4)] * 10

    for i in range(10000):
        indices = np.random.choice(len(x), size=len(x), replace=True)
        x_boot = np.array(x)[indices]
        y_osteo_boot = y_osteo[indices]
        y_nuclei_boot = y_nuclei[indices]

        indices_f6 = np.random.choice(14, size=14, replace=True)
        y_f6_boot = y_f6[indices_f6]

        y_osteo_boot_scaled = y_osteo_boot / np.max(y_osteo_boot)
        y_nuclei_boot_scaled = y_nuclei_boot / np.max(y_nuclei_boot)
        y_f6_boot_scaled = y_f6_boot / np.max(y_f6_boot)

        result = dual_annealing(ssr, bounds, args=(x_boot, y_osteo_boot_scaled, y_nuclei_boot_scaled, y_f6_boot_scaled))
        gammas.append(10**result.x[0])

    return gammas

gammas_csf = bootstrap(y_osteo_present, y_nuclei_present, y_f6_present)
np.savetxt("bootstrap_csf.txt", gammas_csf)


