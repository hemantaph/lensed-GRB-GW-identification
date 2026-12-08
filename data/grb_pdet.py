"""
Short-GRB jet emission, photon flux and Fermi-GBM detection probability.
"""

from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.special import gammainc, gammaincc

MPC_TO_CM = 3.085677581491367e24
KEV_TO_ERG = 1.602176634e-9


class GRB:
    """
    Model short GRBs with a quasi-universal structured jet.

    The "flux_limited" and "full" analyses use the jet parameters of Salafia
    et al. (2023), Table 3. The "pracchia2026" analysis uses the parameters
    for the selected delay-time distribution in Pracchia & Salafia (2026), Table 2.

    Parameters
    ----------
    seed : ``int, optional``
        Seed for the NumPy random number generator. Default is None.
    analysis : ``str, optional``
        Sample selection and jet parameter set. The default "flux_limited"
        and "pracchia2026" apply flux and spectral cuts. "full" also uses
        the GBM trigger efficiency in gbm_trigger_efficiency.txt.
    f_sky : ``float, optional``
        Sky coverage fraction multiplying the GBM selection probability. Default is 0.59.
    dtd_model : ``str, optional``
        Delay-time model selecting the "pracchia2026" jet parameters.
        Choices are "power_law" (default for this analysis) and "log_normal".
        Leave as None for the other analyses. Delay-time hyperparameters
        enter the merger-rate calculation in GRBRedshift.
    dtd : ``str, optional``
        Alias for dtd_model for existing callers.
    theta_c_deg, theta_w_deg : ``float, optional``
        Core and wing angles in degrees. Both profiles use these angles.
    alpha_L, beta_L : ``float, optional``
        Luminosity profile indices between the core and wing, and beyond the wing.
    alpha_Ep, beta_Ep : ``float, optional``
        Corresponding indices for the source-frame spectral peak energy.
    L_star, Ep_star : ``float, optional``
        On-axis peak luminosity scale in erg/s and median spectral peak
        energy in keV at L_c = L_star.
    A : ``float, optional``
        Shape parameter of the on-axis luminosity distribution (A > 1).
    y, sigma_c : ``float, optional``
        Slope of the log Ep_c versus log L_c relation and its scatter in dex.
    alpha : ``float, optional``
        COMP photon spectral index. Default is -0.4.
    p_lim : ``float, optional``
        Lower cut on 50–300 keV peak photon flux in photons cm^-2 s^-1.
    Ep_min, Ep_max : ``float, optional``
        Lower and upper cuts on the observed peak energy in keV.
    reuse_lensed_intrinsics : ``bool, optional``
        If True, consecutive images with identical source redshift and viewing
        angle share one draw of L_c and Ep_c within each pdet_calculator call.
        Default is False (independent draws).

    For parameters set to None, the selected analysis supplies the value.

    Examples
    --------
    >>> grb = GRB(analysis="flux_limited", seed=42)
    >>> result = grb.pdet_grb(0.05, 0.2, 1000., 5e51, 4500.)
    """

    def __init__(
        self, seed=None, analysis="flux_limited", f_sky=0.59, dtd_model=None,
        theta_c_deg=None, theta_w_deg=None, alpha_L=None, beta_L=None,
        alpha_Ep=None, beta_Ep=None, L_star=None, Ep_star=None, A=None,
        y=None, sigma_c=None, alpha=-0.4, p_lim=None, Ep_min=50.0, Ep_max=1e4, dtd=None,
        reuse_lensed_intrinsics=False,
    ):
        self.rng = np.random.default_rng(seed)
        self.reuse_lensed_intrinsics = reuse_lensed_intrinsics
        self.analysis = analysis
        self.f_sky = f_sky
        self.Ep_min = Ep_min
        self.Ep_max = Ep_max
        self.alpha = alpha

        if dtd is not None:
            if dtd_model is not None and dtd != dtd_model:
                raise ValueError("dtd and dtd_model specify different delay models")
            dtd_model = dtd
        if dtd_model is not None and analysis != "pracchia2026":
            raise ValueError("dtd_model applies only to the pracchia2026 population")

        if analysis == "flux_limited":
            defaults = dict(
                theta_c_deg=3.0, theta_w_deg=64.5, alpha_L=4.9, beta_L=1.9,
                alpha_Ep=1.5, beta_Ep=1.5, L_star=5e51, Ep_star=4500.,
                A=2.9, y=0., sigma_c=0.4, p_lim=3.5,
            )
        elif analysis == "full":
            defaults = dict(
                theta_c_deg=2.1, theta_w_deg=63.4, alpha_L=4.7, beta_L=1.6,
                alpha_Ep=1.9, beta_Ep=1.1, L_star=5e51, Ep_star=17700.,
                A=3.2, y=-0.3, sigma_c=0.4, p_lim=1.,
            )
        elif analysis == "pracchia2026":
            self.dtd_model = "power_law" if dtd_model is None else dtd_model
            self.dtd = self.dtd_model
            if self.dtd_model == "power_law":
                defaults = dict(
                    theta_c_deg=2.87, theta_w_deg=61.39, alpha_L=4.93, beta_L=1.95,
                    alpha_Ep=1.37, beta_Ep=0.74, L_star=10**51.74, Ep_star=10**3.50,
                    A=2.78, y=0.06, sigma_c=10**(-0.06)/np.log(10), p_lim=3.5,
                )
            elif self.dtd_model == "log_normal":
                defaults = dict(
                    theta_c_deg=3.01, theta_w_deg=62.82, alpha_L=5.01, beta_L=1.57,
                    alpha_Ep=1.44, beta_Ep=0.71, L_star=10**51.75, Ep_star=10**3.52,
                    A=2.80, y=0.04, sigma_c=10**(-0.06)/np.log(10), p_lim=3.5,
                )
            else:
                raise ValueError("dtd_model must be 'power_law' or 'log_normal'")
        else:
            raise ValueError("analysis must be 'flux_limited', 'full' or 'pracchia2026'")

        self.theta_c = np.deg2rad(defaults["theta_c_deg"] if theta_c_deg is None else theta_c_deg)
        self.theta_w = np.deg2rad(defaults["theta_w_deg"] if theta_w_deg is None else theta_w_deg)
        self.alpha_L = defaults["alpha_L"] if alpha_L is None else alpha_L
        self.beta_L = defaults["beta_L"] if beta_L is None else beta_L
        self.alpha_Ep = defaults["alpha_Ep"] if alpha_Ep is None else alpha_Ep
        self.beta_Ep = defaults["beta_Ep"] if beta_Ep is None else beta_Ep
        self.L_star = defaults["L_star"] if L_star is None else L_star
        self.Ep_star = defaults["Ep_star"] if Ep_star is None else Ep_star
        self.A = defaults["A"] if A is None else A
        self.y = defaults["y"] if y is None else y
        self.sigma_c = defaults["sigma_c"] if sigma_c is None else sigma_c
        self.p_lim = defaults["p_lim"] if p_lim is None else p_lim

        if analysis == "full":
            # grbpop/pdet.py interpolates log efficiency on log(Ep_obs, flux).
            grid = np.loadtxt(Path(__file__).with_name("gbm_trigger_efficiency.txt"))
            self.peak_grid = grid[1:, 0]
            self.flux_grid = grid[0, 1:]
            with np.errstate(divide="ignore"):
                log_efficiency = np.nan_to_num(np.log10(grid[1:, 1:]))
            self.log_response = RegularGridInterpolator(
                (np.log10(self.peak_grid), np.log10(self.flux_grid)),
                log_efficiency, bounds_error=False, fill_value=-100.0,
            )


    # --------------------------------------------------
    # 1. Probability of detection
    # Eq. (19), including additional quality cuts
    # --------------------------------------------------

    def pdet_grb(self, theta_v, zs, luminosity_distance,
                 L_c, Ep_c):
        """
        Calculate the coverage-weighted GBM detection probability and burst observables.

        Parameters
        ----------
        theta_v : ``array_like``
            Viewing angle from the jet axis in radians.
        zs : ``array_like``
            True source redshift.
        luminosity_distance : ``array_like``
            Luminosity distance in Mpc. For a lensed image, use its effective luminosity distance.
        L_c : ``array_like``
            On-axis isotropic-equivalent peak luminosity in erg/s.
        Ep_c : ``array_like``
            On-axis source-frame spectral peak energy in keV.

        Returns
        -------
        result : ``dict``
            pdet_grb is the detection probability including sky coverage.
            grb_photon_flux is the 50–300 keV photon flux in photons cm^-2 s^-1.
            grb_L is the apparent isotropic-equivalent peak luminosity in erg/s.
            grb_Ep and grb_Ep_obs are the source- and observer-frame spectral
            peak energies in keV, respectively.
        """

        # Apparent luminosity and spectral peak energy
        L = self.luminosity(theta_v, L_c)
        Ep = self.spectral_peak_energy(theta_v, Ep_c)

        # Observer-frame spectral peak energy
        Ep_obs = np.asarray(Ep) / (1.0 + np.asarray(zs))

        # Observed photon flux
        p = self.photon_flux(
            L, Ep, zs, luminosity_distance
        )

        pdet = self.f_sky * self.gbm_selection(p, Ep_obs)

        return dict(
            pdet_grb=pdet,
            grb_photon_flux=p,
            grb_L=L,
            grb_Ep=Ep,
            grb_Ep_obs=Ep_obs,
        )

    def gbm_selection(self, flux, Ep_obs):
        """
        Evaluate the GBM selection probability conditional on sky coverage.

        Parameters
        ----------
        flux : ``array_like``
            Observer-frame 50–300 keV peak photon flux in photons cm^-2 s^-1.
        Ep_obs : ``array_like``
            Observer-frame spectral peak energy in keV.

        Returns
        -------
        selection : ``float or ndarray``
            Zero outside the flux and spectral cuts. Within the cuts, the value
            is the tabulated trigger efficiency for "full" and one otherwise.
        """
        flux, Ep_obs = np.broadcast_arrays(flux, Ep_obs)
        flux_cut = flux > self.p_lim
        spectral_cut = (Ep_obs > self.Ep_min) & (Ep_obs < self.Ep_max)
        selected = flux_cut & spectral_cut

        if self.analysis != "full":
            return selected.astype(float)

        # Clamp to the tabulated range as in the authors' pdet_GBM.
        peak = np.clip(Ep_obs, self.peak_grid[0], self.peak_grid[-1])
        p64 = np.clip(flux, self.flux_grid[0], self.flux_grid[-1])
        efficiency = 10.0**self.log_response((np.log10(peak), np.log10(p64)))
        return np.where(selected, efficiency, 0.0)

    # --------------------------------------------------
    # 2. Observed photon flux
    # Eq. (17)
    # --------------------------------------------------

    def photon_flux(self, L, Ep, zs, luminosity_distance):
        """
        Compute the peak photon flux in the observer-frame 50–300 keV band.

        Parameters
        ----------
        L : ``array_like``
            Apparent isotropic-equivalent peak luminosity in erg/s.
        Ep : ``array_like``
            Source-frame spectral peak energy along the line of sight in keV.
        zs : ``array_like``
            True source redshift.
        luminosity_distance : ``array_like``
            Luminosity distance in Mpc. For a lensed image, use its effective luminosity distance.

        Returns
        -------
        p : ``float or ndarray``
            Peak photon flux in photons cm^-2 s^-1.
        """

        # Convert luminosity distance from Mpc to cm
        D_L = np.asarray(luminosity_distance) * MPC_TO_CM

        # Spectral conversion factor in erg/photon
        energy = self.energy_per_photon(Ep, zs)

        # Eq. (17)
        p = (L / (4.0 * np.pi * D_L**2)) / energy

        return p

    # --------------------------------------------------
    # 3. Spectral conversion factor
    # Eq. (18)
    # --------------------------------------------------

    def energy_per_photon(self, Ep, zs):
        """
        Convert between pseudo-bolometric energy flux and GBM photon flux.

        Parameters
        ----------
        Ep : ``array_like``
            Source-frame spectral peak energy along the line of sight in keV.
        zs : ``array_like``
            True source redshift.

        Returns
        -------
        energy : ``float or ndarray``
            Ratio in erg/photon for a cutoff power-law spectrum. The energy
            integral spans 0.1–10^7 keV in the source frame and the photon
            integral spans 50–300 keV in the observer frame.
        """

        # Observer-frame spectral peak energy
        zs = np.asarray(zs)
        Ep_obs = np.asarray(Ep) / (1.0 + zs)

        # Exponential cutoff energy of the COMP spectrum
        E_cut = Ep_obs / (2.0 + self.alpha)

        s = 1.0 + self.alpha

        # Observer-frame Fermi-GBM energy band
        E_min = 50.0
        E_max = 300.0

        # Redshifted pseudo-bolometric energy band
        E_bol_min = 0.1 / (1.0 + zs)
        E_bol_max = 1e7 / (1.0 + zs)

        # Photon number integral
        I_ph = self.gamma_interval(
            s,
            E_min / E_cut,
            E_max / E_cut,
        )

        # Energy integral
        I_en = self.gamma_interval(
            s + 1.0,
            E_bol_min / E_cut,
            E_bol_max / E_cut,
        )

        # Ratio of the two spectral integrals.
        # Factor s accounts for Gamma(s+1)/Gamma(s).
        numerator = KEV_TO_ERG * E_cut * s * I_en

        energy = np.divide(
            numerator,
            I_ph,
            out=np.full_like(I_ph, np.inf),
            where=I_ph > 0,
        )

        return energy

    @staticmethod
    def gamma_interval(s, a, b):
        """
        Evaluate the regularised incomplete gamma integral from a to b.

        Parameters
        ----------
        s : ``float``
            Positive gamma shape parameter.
        a : ``array_like``
            Dimensionless lower integration bound.
        b : ``array_like``
            Dimensionless upper integration bound.

        Returns
        -------
        integral : ``float or ndarray``
            Difference P(s, b) − P(s, a), evaluated using the upper-tail
            functions when a >= s to reduce cancellation.
        """

        integral = np.where(
            a < s,
            gammainc(s, b) - gammainc(s, a),
            gammaincc(s, a) - gammaincc(s, b),
        )

        return np.maximum(integral, 0.0)

    # --------------------------------------------------
    # 4. Apparent luminosity and spectral peak energy
    # --------------------------------------------------

    def luminosity(self, theta_v, L_c):
        """
        Evaluate the jet luminosity profile at the viewing angle.

        Parameters
        ----------
        theta_v : ``array_like``
            Viewing angle from the jet axis in radians.
        L_c : ``array_like``
            On-axis isotropic-equivalent peak luminosity in erg/s.

        Returns
        -------
        L : ``float or ndarray``
            Apparent isotropic-equivalent peak luminosity in erg/s.
        """

        ell = self.angular_profile(
            theta_v, self.alpha_L, self.beta_L
        )

        L = L_c * ell

        return L

    def spectral_peak_energy(self, theta_v, Ep_c):
        """
        Evaluate the spectral peak energy profile at the viewing angle.

        Parameters
        ----------
        theta_v : ``array_like``
            Viewing angle from the jet axis in radians.
        Ep_c : ``array_like``
            On-axis source-frame spectral peak energy in keV.

        Returns
        -------
        Ep : ``float or ndarray``
            Apparent source-frame spectral peak energy in keV.
        """

        eta = self.angular_profile(
            theta_v, self.alpha_Ep, self.beta_Ep
        )

        Ep = Ep_c * eta

        return Ep

    # --------------------------------------------------
    # 5. Universal angular structure
    # Eq. (16)
    # --------------------------------------------------

    def angular_profile(self, theta_v, alpha, beta):
        """
        Evaluate the smoothly broken angular profile, normalised to unity on axis.

        Parameters
        ----------
        theta_v : ``array_like``
            Viewing angle from the jet axis in radians.
        alpha : ``float``
            Power-law index between the core and wing angles (profile ∝ θ^-alpha).
        beta : ``float``
            Power-law index beyond the wing angle (profile ∝ θ^-beta).

        Returns
        -------
        profile : ``float or ndarray``
            Dimensionless angular factor for luminosity or spectral peak energy.
        """

        theta_v = np.asarray(theta_v)
        core = (
            1.0 + (theta_v / self.theta_c)**4
        )**(-alpha / 4.0)

        wing = (
            1.0 + (theta_v / self.theta_w)**4
        )**((alpha - beta) / 4.0)

        profile = core * wing

        return profile

    # --------------------------------------------------
    # 6. Intrinsic population distributions
    # Eqs. (2-4)
    # --------------------------------------------------

    def sample_L_c(self, size):
        """
        Draw on-axis luminosities from the intrinsic jet population.

        Parameters
        ----------
        size : ``int or tuple of int``
            Number of draws or shape of the output array.

        Returns
        -------
        L_c : ``ndarray``
            On-axis isotropic-equivalent peak luminosities in erg/s.
        """

        X = self.rng.gamma(
            shape=1.0 - 1.0 / self.A,
            scale=1.0,
            size=size,
        )

        L_c = self.L_star * X**(-1.0 / self.A)

        return L_c

    def sample_Ep_c(self, L_c):
        """
        Draw on-axis spectral peak energies conditional on luminosity.

        Parameters
        ----------
        L_c : ``array_like``
            On-axis isotropic-equivalent peak luminosity in erg/s.

        Returns
        -------
        Ep_c : ``float or ndarray``
            Source-frame peak energy in keV, drawn with log-normal scatter
            of sigma_c dex around Ep_star * (L_c / L_star)^y.
        """

        # Conditional median spectral peak
        Ep_c_median = self.Ep_star * (
            np.asarray(L_c) / self.L_star
        )**self.y

        # Log-normal dispersion
        scatter = self.rng.normal(
            loc=0.0,
            scale=self.sigma_c,
            size=np.shape(L_c),
        )

        Ep_c = Ep_c_median * 10.0**scatter

        return Ep_c

    # --------------------------------------------------
    # 7. LeR interface for unlensed events
    # --------------------------------------------------

    def pdet_calculator(self, gw_param_dict):
        """
        Calculate GRB detection probabilities for LeR events or lensed images.

        Parameters
        ----------
        gw_param_dict : ``dict``
            Event parameters with matching shapes. Required keys are zs (source
            redshift), luminosity_distance (Mpc) and theta_jn (inclination in
            radians). The viewing angle is measured from the nearer jet pole.
            For lensed images, pass the true source redshift and the effective
            luminosity distance of each image, with images grouped by source.

        Returns
        -------
        result : ``dict``
            Fields returned by pdet_grb, plus grb_L_core (sampled on-axis peak
            luminosity in erg/s), grb_Ep_core (sampled on-axis peak energy in
            keV) and pdet_net (a 0.0 or 1.0 Bernoulli draw with probability
            pdet_grb for each event).
        """

        zs = np.asarray(gw_param_dict["zs"])

        luminosity_distance = np.asarray(
            gw_param_dict["luminosity_distance"]
        )

        theta_jn = np.asarray(
            gw_param_dict["theta_jn"]
        )

        # Viewing angle for a symmetric bipolar jet
        theta_v = np.arccos(
            np.clip(np.abs(np.cos(theta_jn)), 0.0, 1.0)
        )

        if self.reuse_lensed_intrinsics and zs.size > 1:
            # Consecutive images of one burst share its intrinsic properties.
            z = zs.ravel()
            angle = theta_v.ravel()
            new_burst = np.r_[True, (z[1:] != z[:-1]) | (angle[1:] != angle[:-1])]
            burst_index = (np.cumsum(new_burst) - 1).reshape(zs.shape)
            L_c_burst = self.sample_L_c(size=np.count_nonzero(new_burst))
            Ep_c_burst = self.sample_Ep_c(L_c_burst)
            L_c = L_c_burst[burst_index]
            Ep_c = Ep_c_burst[burst_index]
        else:
            L_c = self.sample_L_c(size=zs.shape)
            Ep_c = self.sample_Ep_c(L_c)

        # Calculate probability of detection
        result = self.pdet_grb(
            theta_v=theta_v,
            zs=zs,
            luminosity_distance=luminosity_distance,
            L_c=L_c,
            Ep_c=Ep_c,
        )

        pdet = result["pdet_grb"]

        # Bernoulli realisation of the detection probability
        pdet_net = (
            self.rng.random(zs.shape) < pdet
        ).astype(float)

        result.update(
            grb_L_core=L_c,
            grb_Ep_core=Ep_c,
            pdet_net=pdet_net,
        )

        return result
