"""
Intrinsic short-GRB redshift distribution following Pracchia & Salafia (2026), Eqs. 7–11.
"""

import numpy as np
from astropy.cosmology import FlatLambdaCDM
from scipy.integrate import cumulative_trapezoid
from scipy.special import roots_legendre


def sfr(z, a=0.01, b=2.6, c=3.2, d=6.2):
    """
    Evaluate the Madau–Fragos (2017) cosmic star formation rate density.

    Parameters
    ----------
    z : ``array_like``
        Redshift, supplied as a scalar or array.
    a : ``float, optional``
        SFR amplitude in solar masses per comoving Mpc³ per source-frame year.
    b : ``float, optional``
        Power-law index of the numerator in (1 + z).
    c : ``float, optional``
        Turnover scale in (1 + z).
    d : ``float, optional``
        Denominator exponent. The asymptotic high-redshift slope is b − d.

    Returns
    -------
    rate : ``float or ndarray``
        Star formation rate density in solar masses per comoving Mpc³ per source-frame year.
    """
    x = 1 + np.asarray(z)
    return a * x**b / (1 + (x/c)**d)


class GRBRedshift:
    """
    Compute the source-frame merger rate density and sample observer-frame redshifts.

    The all-sky differential event rate is R(z) (dV_c/dz) / (1 + z), where
    dV_c/dz is the full-sky comoving volume element. The PDF is this rate
    normalised over the configured redshift range.

    Parameters
    ----------
    dtd_model : ``str, optional``
        Delay-time distribution. The default "power_law" uses a delay density
        proportional to τ^-3.33 above 0.04 Gyr. "log_normal" uses a median
        of 0.09 Gyr and a width of 0.14 in ln(τ/Gyr). The "bns" model
        uses a density proportional to τ^-1 above 0.02 Gyr.
    H0 : ``float, optional``
        Hubble constant in km/s/Mpc. Default is 70.
    Om0 : ``float, optional``
        Present-day matter density parameter for flat ΛCDM. Default is 0.3.
    z_max : ``float, optional``
        Upper redshift of the rate grid. Default is 10.
    seed : ``int, optional``
        Seed for the NumPy random number generator. Default is None.
    R0 : ``float, optional``
        Local BNS merger rate density in Gpc^-3 yr^-1. Default is 59.3,
        the GWTC-5.0 FullPop median at z = 0 (Table 2).
    sfr_param : ``dict, optional``
        Madau & Fragos (2017) as adopted by Pracchia & Salafia (2026).
        Overrides for the SFR parameters a, b, c and d in sfr(z).
        Their defaults are 0.01, 2.6, 3.2 and 6.2. The amplitude a
        cancels when the convolution is normalised to R0 at z = 0.
    dtd_model_params : ``dict, optional``
        For power_law and bns, alpha is the exponent in p(τ) ∝ τ^-alpha
        and tau_min is the minimum delay in Gyr. For log_normal,
        tau_median is the median delay in Gyr and sigma_ln_tau is the
        standard deviation of ln(τ/Gyr). The short-GRB defaults are the QUSJ
        medians from Pracchia & Salafia (2026), Table 2.

    Attributes
    ----------
    R0 : ``float``
        Local source-frame rate density in Gpc^-3 yr^-1.
    z : ``ndarray``
        Redshift grid, uniformly spaced in ln(1 + z).
    rate : ``ndarray``
        Source-frame merger rate density on the grid in Mpc^-3 yr^-1.
    total_rate : ``float``
        Intrinsic all-sky event rate through z_max per observer-frame year.

    Examples
    --------
    >>> population = GRBRedshift(dtd_model="power_law", seed=42)
    >>> redshifts = population.sample(100)
    """
    def __init__(
        self, dtd_model="power_law", H0=70., Om0=0.3, z_max=10., seed=None,
        R0=59.3, sfr_param=None, dtd_model_params=None,
    ):
        if not 0 < Om0 < 1 or H0 <= 0 or z_max <= 0:
            raise ValueError("Require 0 < Om0 < 1, H0 > 0 and z_max > 0")
        self.cosmo = FlatLambdaCDM(H0=H0, Om0=Om0)
        if dtd_model not in ("power_law", "log_normal", "bns"):
            raise ValueError("dtd_model must be power_law, log_normal or bns")
        self.dtd_model = dtd_model
        self.R0 = R0
        if not np.isfinite(self.R0) or self.R0 <= 0:
            raise ValueError("R0 must be positive and finite")

        self.sfr_param = dict(a=0.01, b=2.6, c=3.2, d=6.2)
        self.sfr_param.update(sfr_param or {})
        delay_defaults = {
            "power_law": dict(alpha=3.33, tau_min=0.04),
            "log_normal": dict(tau_median=0.09, sigma_ln_tau=0.14),
            "bns": dict(alpha=1., tau_min=0.02),
        }
        self.dtd_model_params = delay_defaults[dtd_model]
        if dtd_model_params is not None:
            unknown = dtd_model_params.keys() - self.dtd_model_params.keys()
            if unknown:
                raise ValueError(f"Unknown delay parameters for {dtd_model}: {sorted(unknown)}")
            self.dtd_model_params.update(dtd_model_params)
        self.rng = np.random.default_rng(seed)
        self.z = np.expm1(np.linspace(0, np.log1p(z_max), 4097))
        self.rate = self._rate_grid(self.R0, self.sfr_param, self.dtd_model_params)
        volume = 4*np.pi*self.cosmo.differential_comoving_volume(self.z).value
        density = self.rate * volume / (1+self.z)
        counts = cumulative_trapezoid(density, self.z, initial=0)
        self.total_rate = counts[-1]  # all-sky observer yr^-1 up to z_max
        self._pdf = density/self.total_rate
        self._cdf = counts/self.total_rate

    def _rate_grid(self, R0, sfr_param, dtd_model_params):
        for name, value in dtd_model_params.items():
            if not np.isfinite(value) or (name != "alpha" and value <= 0):
                raise ValueError(f"Invalid delay parameter {name}={value}")
        integral = self.convolution(self.z, sfr_param=sfr_param, dtd_model_params=dtd_model_params)
        if not np.all(np.isfinite(integral)) or integral[0] <= 0 or np.any(integral < 0):
            raise ValueError("The delay-weighted SFR must be finite, nonnegative and positive at z=0")
        return R0 * 1e-9 * integral / integral[0]

    def convolution(self, z, sfr_param=None, dtd_model_params=None):
        """
        Integrate the formation rate over delay times allowed by the cosmic age at z.

        The quadrature is performed in ln(τ/Gyr), with the star formation rate
        evaluated at cosmic time t(z) − τ.

        Parameters
        ----------
        z : ``array_like``
            Redshift, supplied as a scalar or array.

        sfr_param, dtd_model_params : ``dict, optional``
            Complete SFR and delay parameter sets. Defaults to the population values.

        Returns
        -------
        integral : ``float or ndarray``
            Delay-weighted star formation rate, up to a model-dependent constant.
            The ratio to its value at z = 0 sets the merger rate evolution.
        """
        sfr_param = self.sfr_param if sfr_param is None else sfr_param
        dtd_model_params = self.dtd_model_params if dtd_model_params is None else dtd_model_params
        age = self.cosmo.age(z).value
        if self.dtd_model == "log_normal":
            log_median = np.log(dtd_model_params["tau_median"])
            sigma = dtd_model_params["sigma_ln_tau"]
            lower = log_median - 12*sigma
            upper = np.minimum(np.log(age), log_median + 12*sigma)
        else:
            lower = np.log(dtd_model_params["tau_min"])
            upper = np.log(age)
        width = np.maximum(upper-lower, 0)
        nodes, weights = roots_legendre(96)
        log_tau = lower + width[..., None]*(1+nodes)/2
        tau = np.exp(log_tau)
        t_form = np.maximum(age[..., None]-tau, 1e-14)
        # Analytic inverse age for flat matter + Lambda, with Tcmb0=0.
        om = self.cosmo.Om0
        scale = 2*self.cosmo.hubble_time.value/(3*np.sqrt(1-om))
        x = (np.sqrt((1-om)/om)/np.sinh(t_form/scale))**(2/3)
        if self.dtd_model == "log_normal":
            kernel = np.exp(-0.5*((log_tau-log_median)/sigma)**2)/(sigma*np.sqrt(2*np.pi))
        else:
            alpha = dtd_model_params["alpha"]
            kernel = tau**(1-alpha)  # p(tau) d tau, up to a constant
        return width/2 * np.sum(weights*sfr(x-1, **sfr_param)*kernel, axis=-1)

    def merger_rate_density(
        self, z, R0=None, a=None, b=None, c=None, d=None,
        alpha=None, tau_min=None, tau_median=None, sigma_ln_tau=None,
    ):
        """
        Interpolate the source-frame merger rate density.

        Omitted hyperparameters inherit the population settings. Overrides
        apply only to this evaluation.

        Parameters
        ----------
        z : ``array_like``
            Redshift, supplied as a scalar or array.
        R0 : ``float, optional``
            Local source-frame rate density in Gpc^-3 yr^-1. The constructor
            default is 59.3 (GWTC-5.0 FullPop BNS median).
        a, b, c, d : ``float, optional``
            SFR parameters in a*(1+z)^b / (1 + ((1+z)/c)^d).
            Defaults are 0.01, 2.6, 3.2 and 6.2. The amplitude a cancels
            in the rate normalisation R(z) = R0 * I(z)/I(0).
        alpha, tau_min : ``float, optional``
            Index in p(τ) ∝ τ^-alpha and minimum delay in Gyr.
            Defaults are (3.33, 0.04) for power_law and (1, 0.02) for bns.
        tau_median, sigma_ln_tau : ``float, optional``
            Median delay in Gyr and standard deviation of ln(τ/Gyr)
            for log_normal. Defaults are 0.09 and 0.14.

        Returns
        -------
        rate : ``float or ndarray``
            Merger rate density in Mpc^-3 yr^-1.

        Raises
        ------
        ValueError
            If any redshift lies outside the configured grid.
        """
        if np.any(np.asarray(z)<0) or np.any(np.asarray(z)>self.z[-1]):
            raise ValueError("Redshift outside the configured rate grid")
        sfr_values = dict(a=a, b=b, c=c, d=d)
        delay_values = dict(alpha=alpha, tau_min=tau_min, tau_median=tau_median,
                            sigma_ln_tau=sigma_ln_tau)
        sfr_changes = {k: v for k, v in sfr_values.items() if v is not None}
        delay_changes = {k: v for k, v in delay_values.items() if v is not None}
        unknown = delay_changes.keys() - self.dtd_model_params.keys()
        if unknown:
            raise ValueError(f"Unknown delay parameters for {self.dtd_model}: {sorted(unknown)}")
        if R0 is None:
            R0 = self.R0
        elif not np.isfinite(R0) or R0 <= 0:
            raise ValueError("R0 must be positive and finite")

        if sfr_changes or delay_changes:
            rate = self._rate_grid(R0, self.sfr_param | sfr_changes,
                                   self.dtd_model_params | delay_changes)
            return np.interp(z, self.z, rate)
        return np.interp(z, self.z, self.rate) * (R0 / self.R0)

    def pdf(self, z):
        """
        Evaluate the observer-frame redshift probability density.

        Parameters
        ----------
        z : ``array_like``
            Redshift, supplied as a scalar or array.

        Returns
        -------
        density : ``float or ndarray``
            Probability per unit redshift, zero outside the grid.
        """
        return np.interp(z, self.z, self._pdf, left=0, right=0)

    def cdf(self, z):
        """
        Evaluate the cumulative observer-frame redshift distribution.

        Parameters
        ----------
        z : ``array_like``
            Redshift, supplied as a scalar or array.

        Returns
        -------
        probability : ``float or ndarray``
            Probability of an event at or below z, bounded by zero and one.
        """
        return np.interp(z, self.z, self._cdf, left=0, right=1)

    def sample(self, size):
        """
        Draw intrinsic event redshifts by inverse-CDF sampling.

        Parameters
        ----------
        size : ``int or tuple of int``
            Number of draws or shape of the output array.

        Returns
        -------
        redshifts : ``ndarray``
            Redshift draws from the observer-frame event distribution.
        """
        return np.interp(self.rng.random(size), self._cdf, self.z)

    def luminosity_distance(self, z):
        """
        Compute the luminosity distance in the configured cosmology.

        Parameters
        ----------
        z : ``array_like``
            Redshift, supplied as a scalar or array.

        Returns
        -------
        distance : ``float or ndarray``
            Luminosity distance in Mpc.
        """
        return self.cosmo.luminosity_distance(z).value
