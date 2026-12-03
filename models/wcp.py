"""Weighted conformal prediction (WCP) baselines of Lei & Candes (2021), run through the R package cfcausal.

These are the Naive / Exact / Inexact baselines reported in the paper (previously only in the authors' notebooks).
"""
import numpy as np
from sklearn.model_selection import train_test_split
import rpy2.robjects.numpy2ri
from rpy2 import robjects
from rpy2.robjects.packages import importr

rpy2.robjects.numpy2ri.activate()
cfcausal = importr("cfcausal")

# Propensity score passed to cfcausal: the true score for synthetic data, logistic regression otherwise
ps_funcs = {"synthetic": robjects.r('function(Y, X, Xtest, ...) (1 + stats::pbeta(Xtest[, 1], 2, 4)) / 4'),
            "real":      robjects.r('''function(Y, X, Xtest, ...) {
                                         data <- data.frame(Y = Y, as.data.frame(X))
                                         fit  <- glm(Y ~ ., data = data, family = "binomial", ...)
                                         as.numeric(predict(fit, as.data.frame(Xtest), type = "response"))}''')}


def wcp_experiment(df, algo="nest", exact=False, alpha=0.1, test_frac=0.1, data_model="real"):

    if len(df) == 2:
        train_data, test_data = df
    else:
        train_data, test_data = train_test_split(df, test_size=test_frac, random_state=42)

    X, T, Y = train_data.filter(like='X').values, train_data['T'].values.astype(int), train_data['Y'].values
    X_test  = test_data.filter(like='X').values

    kwargs  = dict(exact=exact) if algo == "nest" else dict()
    CIfun   = cfcausal.conformalIte(X, robjects.FloatVector(Y), robjects.IntVector(T), alpha=alpha, algo=algo,
                                    type="CQR", quantiles=robjects.FloatVector([alpha / 2, 1 - alpha / 2]),
                                    outfun="quantBoosting", useCV=False, psfun=ps_funcs[data_model], **kwargs)
    CI      = CIfun(X_test)
    lower_bound, upper_bound = np.asarray(CI.rx2("lower")), np.asarray(CI.rx2("upper"))

    True_effects = test_data['Y1'].values - test_data['Y0'].values
    CATE         = test_data['CATE'].values

    conditional_coverage   = np.mean((True_effects >= lower_bound) & (True_effects <= upper_bound))
    average_interval_width = np.mean(upper_bound - lower_bound)
    PEHE                   = np.sqrt(np.mean((CATE - (upper_bound + lower_bound) / 2) ** 2))

    return conditional_coverage, average_interval_width, PEHE


def naive(df, **kwargs):
    return wcp_experiment(df, algo="naive", **kwargs)


def exact_nested(df, **kwargs):
    return wcp_experiment(df, algo="nest", exact=True, **kwargs)


def inexact_nested(df, **kwargs):
    return wcp_experiment(df, algo="nest", exact=False, **kwargs)
