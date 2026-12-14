#######################################################################################################################
# Randomized Trials Augmented by Observational Data with Misclassified Outcomes
#   Replicate the illustrative results done in SAS
#
# Paul Zivich
#######################################################################################################################

# Setup environment
import numpy as np
import pandas as pd
from delicatessen import MEstimator
from delicatessen.estimating_equations import ee_regression, ee_mean
from delicatessen.utilities import inverse_logit

# Pre-processing the data for manipulation in the estimating functions
d = pd.read_csv("exdata.csv")
d['art_male'] = d['art'] * d['male']
d['delta'] = d['delta'].fillna(-99)
d['C'] = 1
d0 = d.copy()
d0['art'] = 0
d0['art_male'] = d0['art'] * d0['male']

r = np.asarray(d['r'])
a = np.asarray(d['art'])
y = np.asarray(d['y'])
v = np.asarray(d['delta'])
W = np.asarray(d[['C', 'male']])
X = np.asarray(d[['C', 'art', 'male', 'art_male']])
X0 = np.asarray(d0[['C', 'art', 'male', 'art_male']])
n = d.shape[0]


# Defining the stacked estimating functions (same as SAS)

def psi(theta):
    delta_1, delta_2, delta_3 = theta[:3]
    mu1 = theta[3]
    mu0_trial, mu0_obs, mu0_sw, mu0_swc, mu0_ym, mu0_ymc, mu0_aw, mu0_awc = theta[4:12]
    alpha = theta[12:14]
    beta_1 = theta[14:18]
    beta_2 = theta[18:-2]
    sensitivity = theta[-2]
    specificity = theta[-1]

    # Sampling nuisance model
    ef_prs = ee_regression(alpha, X=W, y=r, model='logistic')
    pi_s = inverse_logit(np.dot(W, alpha))
    iosw = d['r'] + (1-d['r']) * pi_s / (1-pi_s)

    # Outcome nuisance model
    ef_my = ee_regression(beta_1, X=X, y=y, model='logistic')
    y0_hat = inverse_logit(np.dot(X0, beta_1))

    # Outcome nuisance model (weighted)
    ef_myw = ee_regression(beta_2, X=X, y=y, model='logistic', weights=iosw)
    y0_tilde = inverse_logit(np.dot(X0, beta_2))

    # Trial-only estimators
    ef_y1 = ee_mean(theta=mu1, y=v, weights=r*d['art'])
    ef_y0_trial = ee_mean(theta=mu0_trial, y=v, weights=r*(1-d['art']))

    # Estimating measurement error parameters
    ef_sens = r * v * (y - sensitivity)
    ef_spec = r * (1-v) * ((1-y) - specificity)

    # Observational-only estimator
    ef_y0_obs = ee_mean(theta=mu0_obs, y=y, weights=1-r)

    # IOSW estimator(s) for the control arm
    ef_y0_sw = ee_mean(theta=mu0_sw, y=y, weights=(1-a)*iosw)
    ef_y0_swc = np.ones(n) * mu0_swc * (sensitivity + specificity - 1) - (mu0_sw + specificity - 1)

    # G-computation estimator(s) for the control arm
    ef_y0_ym = ee_mean(theta=mu0_ym, y=y0_hat, weights=r)
    ef_y0_ymc = np.ones(n) * mu0_ymc * (sensitivity + specificity - 1) - (mu0_ym + specificity - 1)

    # AIPW estimator(s) for the control arm
    ef_y0_aw = ee_mean(theta=mu0_aw, y=y0_tilde, weights=r)
    ef_y0_awc = np.ones(n) * mu0_awc * (sensitivity + specificity - 1) - (mu0_aw + specificity - 1)

    # Risk difference estimates
    ef_rd_trial = np.ones(n) * (mu1 - mu0_trial) - delta_1
    ef_rd_ucorr = np.ones(n) * (mu1 - mu0_aw) - delta_2
    ef_rd_corrt = np.ones(n) * (mu1 - mu0_awc) - delta_3

    # Returning stacked estimating function
    return np.vstack([ef_rd_trial, ef_rd_ucorr, ef_rd_corrt,
                      ef_y1, ef_y0_trial, ef_y0_obs, ef_y0_sw, ef_y0_swc, ef_y0_ym, ef_y0_ymc, ef_y0_aw, ef_y0_awc,
                      ef_prs, ef_my, ef_myw, ef_sens, ef_spec])


# Applying M-estimator for estimation
init_vals = [0., 0., 0., ] + [0.5, ]*9 + [0., 0.] + [0., 0., 0., 0., ]*2 + [0.75, 0.75]
estr = MEstimator(psi, init=init_vals)
estr.estimate()
estr.print_results(subset=[0, 1, 2], decimals=3)

# ==============================================================
#               Estimation Method: M-estimator
# --------------------------------------------------------------
# No. Observations:        4474 | No. Parameters:             24
# Solving algorithm:         lm | Max Iterations:           5000
# Solving tolerance:      1e-09 | Allow P-Inverse:             1
# Derivative Method:     approx | Deriv Approx:            1e-09
# Small N Correction:      None | Distribution:           Z-stat
# ==============================================================
#    Theta   StdErr  Z-score      LCL      UCL  P-value  S-value
# --------------------------------------------------------------
#   -0.052    0.027   -1.882   -0.105    0.002    0.060    4.063
#   -0.124    0.015   -8.429   -0.152   -0.095    0.000   54.667
#   -0.053    0.018   -2.911   -0.089   -0.017    0.004    8.115
# ==============================================================
