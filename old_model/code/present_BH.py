import os
import numpy as np
from scipy.optimize import basinhopping
from model import solve_ivp_model
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


osteo_present = np.loadtxt(os.path.join(DATA_DIR, "F4wCSF.csv"), delimiter= ",")

nuclei_present = np.loadtxt(os.path.join(DATA_DIR, "F5wCSF.csv"), delimiter= ",")

f6_present = np.loadtxt(os.path.join(DATA_DIR, "F6WCSF.csv"))

x = [0,4,8,16,24,48,72]

y_osteo_present = osteo_present[:, 1]
y_ost_pre_scaled = y_osteo_present/np.max(y_osteo_present)

y_nuclei_present = nuclei_present[:, 1]
y_nuc_pre_scaled = y_nuclei_present/np.max(y_nuclei_present)


y_f6_present = f6_present[:,1]



def ssr(params, t, y_total, y_nuclei):

    params = 10**params

    gamma = params[0]

    y0_full = np.full(50,1e-8)
    y0_full[:10] = params[1:]



    try:
        sol = solve_ivp_model(gamma, y0_full, t)
        solution = sol.y.T
    except:
        return 1e10

    if np.any(np.isnan(solution)) or np.any(np.isinf(solution)):
        return 1e10

    total = np.sum(solution, axis=1)
    mean_nuclei = np.sum((np.arange(1, 51) * solution), axis = 1) / total

    resid_osteo = (y_total - total)/y_total
    resid_nuclei = (y_nuclei - mean_nuclei)/y_nuclei


    return np.sum(resid_osteo**2) + np.sum(resid_nuclei**2)


initial = np.full(11, np.log10(1e-8))
initial[0] = np.log10(1e-4)
initial[1] = np.log10(186)


result_csf = basinhopping(ssr, initial, minimizer_kwargs= {"args": (x, y_ost_pre_scaled, y_nuc_pre_scaled)})


csf_gamma = 10**result_csf.x[0]
csf_y0 = 10**result_csf.x[1:]
csf_y0_full = np.full(50,1e-8)
csf_y0_full[:10] = csf_y0




csf_preds = solve_ivp_model(csf_gamma, csf_y0_full, x)

total_csf = np.sum(csf_preds.y.T, axis=1)
mean_nuclei_csf = np.sum((np.arange(1, 51) * csf_preds.y.T), axis = 1) / total_csf



with open("results_BH_present.txt", "w") as f:
    f.write("WITH CSF: gamma = {}".format(csf_gamma))


fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10,5))

ax1.plot(x, y_osteo_present, 'o', color='blue', label='CSF data')
ax1.plot(x, total_csf, color='blue', label='CSF model')
ax1.set_xlabel('Time (hours)')
ax1.set_ylabel('Total Osteoclasts')
ax1.set_title('Figure 4')
ax1.legend()

ax2.plot(x, y_nuclei_present, 'o', color='blue', label='CSF data')
ax2.plot(x, mean_nuclei_csf, color='blue', label='CSF model')
ax2.set_xlabel('Time (hours)')
ax2.set_ylabel('Mean Nuclei per Osteoclast')
ax2.set_title('Figure 5')
ax2.legend()


plt.tight_layout()
plt.savefig("plot_BH_present.png")
