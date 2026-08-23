from scipy.stats import mannwhitneyu


def compare_gamma(gammas_with_csf, gammas_without_csf):
    stat, p_value = mannwhitneyu(gammas_with_csf, gammas_without_csf)
    return stat, p_value
