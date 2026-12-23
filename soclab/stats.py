"""Whether a filter is honest, not whether it is smooth.

Two numbers do it and they answer different questions. The normalised estimation error squared asks
whether the covariance is the right size: a filter that says it is good to 1% and is good to 5% has an
error of five sigma, and the NEES says so where a plot of the estimate would not. The innovation
autocorrelation asks whether the filter has already used the information it was given: white
innovations mean nothing is left in the residuals, correlated ones mean the model is wrong.

The band is the chi-square one, computed by the Wilson-Hilferty approximation rather than a table:
for ``n`` samples of a 2-state NEES the sum is chi-square with ``2 n`` degrees of freedom, and the
approximation is good to a fraction of a percent at these counts.
"""
import math
import numpy as np

#: two states, so two degrees of freedom per sample
DOF = 2


def nees(errors, variances):
    """The normalised estimation error squared, per sample: e' P^-1 e on the state of charge alone.

    Only the SoC error is scored. The RC voltage is a state the filter carries but nobody measures, and
    including it would let a good RC estimate hide a bad charge estimate.
    """
    return np.asarray(errors) ** 2 / np.asarray(variances)


def _z(p):
    """The standard normal quantile, by the Acklam rational approximation, to 1e-9."""
    a = (-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
         1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00)
    b = (-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
         6.680131188771972e+01, -1.328068155288572e+01)
    c = (-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
         -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00)
    d = (7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
         3.754408661907416e+00)
    plow, phigh = 0.02425, 1.0 - 0.02425
    if p < plow:
        q = math.sqrt(-2.0 * math.log(p))
        return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    if p > phigh:
        q = math.sqrt(-2.0 * math.log(1.0 - p))
        return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / \
               ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0)
    q = p - 0.5
    r = q * q
    return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / \
           (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)


def chi2_quantile(p, dof):
    """The chi-square quantile by Wilson-Hilferty: (1 - 2/(9d) + z sqrt(2/(9d)))^3 d."""
    d = float(dof)
    return d * (1.0 - 2.0 / (9.0 * d) + _z(p) * math.sqrt(2.0 / (9.0 * d))) ** 3


def nees_band(n_samples, dof=DOF, level=0.95):
    """The two-sided band the mean NEES has to sit in if the covariance is the right size."""
    lo_p = 0.5 * (1.0 - level)
    hi_p = 1.0 - lo_p
    return (chi2_quantile(lo_p, dof * n_samples) / n_samples,
            chi2_quantile(hi_p, dof * n_samples) / n_samples)


def whiteness(normalised_innovations):
    """Mean, variance and lag-1 autocorrelation of the normalised innovations.

    A filter that has used its information leaves a white sequence: mean zero, variance one, and no
    correlation between one step and the next. Anything else is the model talking.
    """
    v = np.asarray(normalised_innovations, dtype=float)
    v = v - v.mean()
    var = float(np.mean(v ** 2))
    lag1 = float(np.mean(v[1:] * v[:-1]) / var) if var > 0.0 else 0.0
    return {"mean": float(np.mean(normalised_innovations)), "variance": var, "lag1": lag1}
