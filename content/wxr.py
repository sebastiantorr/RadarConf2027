"""
wxr: shared module for the RadarConf'27 tutorial
"Weather Radar Signal Processing: From Raw Returns to Operational Data Products"

Every notebook imports this module. It holds the course constants, the one
time-series simulator, the reference estimators, and the data loader, so that
widgets never depend on student code or on another notebook.

Conventions (used in every notebook)
  V ∝ exp(-j 4π r / λ)   so the phase changes by -4π v Ts / λ per pulse
  v > 0                  moving away from the radar
  f_d = -2 v / λ         Doppler frequency;  va = λ / (4 Ts)
  R(l) = E[V*(m) V(m+l)] autocorrelation;  R_HV = E[V_H* V_V]
  Powers are linear and in the same units as |V|^2 unless a name ends in _db.

Contents in this version (NB1 to NB7)
  constants ............ C, LAM, TS, VA, M_DEF, SIGMA_C, BANDS, BENCH, BENCH_POL, reference radar
  random signals ....... crandn, scatterer_sum
  simulator ............ gaussian_spectrum, simulate, simulate_mix, simulate_dual
  correlation .......... rho_gauss, var_of_average, independent_samples, sd_db, pulses_for_db
  estimators ........... autocorr, moments, moments_lags, hybrid, polarimetric, rhohv_lag1, dualpol
  polarimetry (NB4) .... pol_sd_theory, pol_pulses, kdp_ls, phidp_radial_truth,
                         simulate_phidp_radial
  error theory (NB3) ... lag_covariance, moment_sd_theory, crlb_moments, dwell_calc
  noise (NB3) .......... noise_rbr (radial-by-radial, one channel at a time)
  spectra (NB2) ........ vel_axis, periodogram, expected_periodogram, spectral_moments,
                         true_moments, wrap
  windows .............. window, window_meff, window_sigma0, WINDOWS, WINDOW_LABELS
  clutter (NB5) ........ simulate_clutter, canceller, regression_filter, clutter_shape,
                         notch_halfwidth, mainlobe_width, choose_window, clutter_filter,
                         lags_from_spectrum, dualpol_notch, cpa, censor_dbfordb
  ambiguities (NB6) .... TS_SZ, ra, overlay_r1, overlay_bias, batch_classify, phase_code,
                         trip_phase, simulate_trips, cohere, sz_notch_mask, sz_process, sz_recover,
                         KAPPAS, sprt_times, simulate_sprt, sprt_velocities, sprt_rules,
                         dealias_sprt, dealias_pair, sprt_segments, sprt_process
  data quality (NB7) ... erlang_sf, erlang_isf, lag_sum, sqi, censor_snr,
                         ovs_correlation, whitening, noise_enhancement, ovs_power_sd,
                         ovs_vrf, ovs_bias_db, simulate_ovs, ovs_power
  scan design (NB7) .... range_to_height, tilt_time, parse_tilts, scan_check
  radar equation ....... rwf, snr_weather, snr_point, dbz_from_snr
  geometry ............. beam_height, rotation_width
  tables ............... interp_grid (multilinear lookup in precomputed tables),
                         threshold_for_pfa, snr_at_pd
  data ................. load_sector (class Sector)
  radar images ......... load_views (class View), ppi (the maps that open the notebooks)
  panels ............... live_panel (figure as an image, sliders update on release,
                         optional collapsed advanced controls, optional note line,
                         optional sync function that sets one control from another)
  style ................ use_style

numpy only (no scipy), so everything runs under Pyodide.
"""
import numpy as np

__version__ = "0.7.6 (1 Jan 2027)"

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
C = 2.998e8                 # speed of light (m/s)
LAM = 0.107                 # course wavelength, S band (m)
TS = 1.0e-3                 # course PRT (s)
VA = LAM / (4 * TS)         # 26.75 m/s
M_DEF = 64                  # course default pulses per dwell
SIGMA_C = 0.28              # ground clutter spectrum width (m/s)
BANDS = {"S (10.7 cm)": 0.107, "C (5.3 cm)": 0.053, "X (3.2 cm)": 0.032}

# WSR-88D estimate accuracies (Doviak and Zrnić 1993, Table 6.1):
# variable -> (required SD, SNR in dB, spectrum width in m/s). Z in dB, v and σv in m/s.
# The table gives no SNR for Z; Eq. 6.13 assumes a large SNR, so None (signal only).
# Z is also averaged over 4 or 8 range samples (1 or 2 km) and 6 to 64 samples in time.
BENCH = {"Z": (1.0, None, 4.0), "v": (1.0, 8.0, 4.0), "sv": (1.0, 10.0, 4.0)}
Z_RANGE_AVG = 4             # range samples averaged for Z (Table 6.1: 4 or 8)

# Reference radar: the WSR-88D as listed in Doviak and Zrnić (1993), Table 3.1.
# 1° beam, 1.57-µs short pulse, receiver filter 0.80 MHz wide at 6 dB (modeled as
# Gaussian, their Eq. 3.37), and a reflectivity of -7.5 dBZ at 50 km giving 0 dB SNR.
# The point-target optimum would be B6 = 1.04/τ (their Eq. 3.39).
TAU = 1.57e-6               # short pulse (s)
B6 = 0.80e6                 # receiver 6-dB bandwidth (Hz)
B6TAU = B6 * TAU            # 1.256
BEAM_DEG = 1.0              # one-way half-power beamwidth θ1 (deg)
K2 = 0.93                   # |K|^2 for water
ZMIN_50KM = -7.5            # dBZ at 50 km that gives 0 dB SNR with the reference waveform
DB = 10 / np.log(10)        # 4.343: dB per unit relative error (first order; see sd_db)


def va(lam=LAM, Ts=TS):
    """Unambiguous velocity λ/(4Ts)."""
    return lam / (4 * Ts)


# ----------------------------------------------------------------------------
# Random signals
# ----------------------------------------------------------------------------
def _rng(rng):
    return rng if rng is not None else np.random.default_rng()


def crandn(shape, rng=None):
    """Zero-mean circular complex Gaussian samples with E|x|^2 = 1."""
    rng = _rng(rng)
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2)


def scatterer_sum(amps, phases):
    """One complex sample per row: sum over scatterers of a_k exp(j phi_k).
    amps: (N,) or broadcastable to phases; phases: (n_real, N)."""
    return np.sum(amps * np.exp(1j * phases), axis=-1)


# ----------------------------------------------------------------------------
# Simulator: frequency-domain method (Zrnić 1975)
# ----------------------------------------------------------------------------
def gaussian_spectrum(L, v, sv, Ts=TS, lam=LAM, n_alias=3):
    """Gaussian Doppler spectrum sampled on the L DFT bins (np.fft order),
    folded into ±va, normalized to sum to 1."""
    f = np.fft.fftfreq(L, d=Ts)
    fs = 1.0 / Ts
    fd = -2.0 * v / lam
    sf = 2.0 * sv / lam
    p = np.zeros(L)
    for k in range(-n_alias, n_alias + 1):
        p += np.exp(-0.5 * ((f - fd - k * fs) / sf) ** 2)
    return p / p.sum()


def simulate(M, S=1.0, v=0.0, sv=2.0, N=0.0, Ts=TS, lam=LAM, n=1, rng=None, oversample=8):
    """Weather time series with a Gaussian Doppler spectrum plus white noise.

    Each DFT coefficient gets an exponentially distributed power (mean set by the
    spectrum) and a uniform phase; the inverse DFT gives a complex Gaussian
    sequence with the right correlation. The sequence is generated oversample
    times longer than M and truncated, so it is not forced to be periodic.

    Returns an (n, M) complex array; E|V|^2 = S + N.
    """
    rng = _rng(rng)
    shape = (n, M)
    if sv <= 0:                              # zero width: one random phasor rotating at v
        m = np.arange(M)
        s = np.sqrt(S) * crandn((n, 1), rng) * np.exp(-1j * 4 * np.pi * v * m * Ts / lam)
    else:
        L = int(max(oversample * M, 1024))
        p = gaussian_spectrum(L, v, sv, Ts, lam)
        power = -np.log(1.0 - rng.random((n, L)))          # exponential, mean 1
        phase = 2 * np.pi * rng.random((n, L))             # uniform
        X = L * np.sqrt(S * p * power) * np.exp(1j * phase)
        s = np.fft.ifft(X, axis=-1)[:, :M]
    if N > 0:
        s = s + np.sqrt(N) * crandn(shape, rng)
    return s


def simulate_mix(M, comps, N=0.0, Ts=TS, lam=LAM, n=1, rng=None):
    """Sum of independent Gaussian-spectrum components plus white noise.
    comps: list of (S, v, sv). The spectrum of the sum is the sum of the spectra."""
    rng = _rng(rng)
    s = sum(simulate(M, S_, v_, sv_, 0.0, Ts, lam, n, rng) for S_, v_, sv_ in comps)
    if N > 0:
        s = s + np.sqrt(N) * crandn((n, M), rng)
    return s


def simulate_dual(M, S_h=1.0, zdr_db=0.0, rho_hv=0.99, phidp_deg=0.0, v=0.0, sv=2.0,
                  N_h=0.0, N_v=0.0, Ts=TS, lam=LAM, n=1, rng=None):
    """Simultaneous H and V time series. Both channels share the Doppler spectrum;
    S_v = S_h / ZDR, the copolar correlation is rho_hv and the phase of
    R_HV = E[V_H* V_V] is phidp. Noise is independent in each channel."""
    rng = _rng(rng)
    sh = simulate(M, 1.0, v, sv, 0.0, Ts, lam, n, rng)
    si = simulate(M, 1.0, v, sv, 0.0, Ts, lam, n, rng)
    S_v = S_h / 10 ** (zdr_db / 10)
    vh = np.sqrt(S_h) * sh
    vv = np.sqrt(S_v) * (rho_hv * sh + np.sqrt(max(1 - rho_hv ** 2, 0)) * si) * np.exp(1j * np.radians(phidp_deg))
    if N_h > 0:
        vh = vh + np.sqrt(N_h) * crandn((n, M), rng)
    if N_v > 0:
        vv = vv + np.sqrt(N_v) * crandn((n, M), rng)
    return vh, vv


# ----------------------------------------------------------------------------
# Correlation and independent samples
# ----------------------------------------------------------------------------
def rho_gauss(m, sv, Ts=TS, lam=LAM):
    """Correlation coefficient |ρ(m Ts)| for a Gaussian spectrum of width sv."""
    return np.exp(-8.0 * (np.pi * sv * np.asarray(m) * Ts / lam) ** 2)


def var_of_average(M, sv=2.0, Ts=TS, lam=LAM, rho=None):
    """Normalized variance of the average of M power samples |V|^2 from a complex
    Gaussian signal (no noise):  (1/M^2) Σ_{m=-(M-1)}^{M-1} (M - |m|) |ρ(m)|^2.
    rho: optional function of the lag (in pulses) that replaces the Gaussian model."""
    m = np.arange(-(M - 1), M)
    r = rho(np.abs(m)) if rho is not None else rho_gauss(np.abs(m), sv, Ts, lam)
    return float(np.sum((M - np.abs(m)) * np.abs(r) ** 2) / M ** 2)


def independent_samples(M, sv=2.0, Ts=TS, lam=LAM):
    """M_I = 1 / var_of_average."""
    return 1.0 / var_of_average(M, sv, Ts, lam)


def sd_db(rel_sd):
    """Standard deviation in dB of a power estimate whose relative SD is rel_sd,
    as Doviak and Zrnić define it in Eq. 6.13: σZ = 10 log10(1 + SD(S)/S).
    Valid for SD/S << 1; a single sample (M = 1) has 5.6 dB instead."""
    return 10 * np.log10(1 + np.asarray(rel_sd))


def pulses_for_db(target_db, sv, Ts=TS, lam=LAM, M_max=20000):
    """Smallest M whose averaged power has σZ = target_db by Doviak and Zrnić
    Eq. 6.13, with the variance from Eq. 6.12 (var_of_average). Signal only."""
    for M in range(1, M_max + 1):
        if sd_db(np.sqrt(var_of_average(M, sv, Ts, lam))) <= target_db:
            return M
    return None


# ----------------------------------------------------------------------------
# Estimators
# ----------------------------------------------------------------------------
def autocorr(V, lag, axis=-1):
    """R̂(lag) = (1/(M-lag)) Σ V*(m) V(m+lag) along axis."""
    V = np.moveaxis(np.asarray(V), axis, -1)
    if lag == 0:
        return np.mean(np.abs(V) ** 2, axis=-1)
    return np.mean(np.conj(V[..., :-lag]) * V[..., lag:], axis=-1)


def moments(V, N, Ts=TS, lam=LAM, axis=-1):
    """Reference single-channel estimators (the elementary autocorrelation chain:
    Doviak and Zrnić Eqs. 6.28 for S, 6.18–6.19 for v, 6.27 for w and 6.32 for w12).
    Returns a dict with R0, R1, R2, S (signal power), snr_db, v (pulse pair),
    w (R0/R1 width) and w12 (R1/R2 width). Widths are 0 where the log argument
    is below 1, NaN where S <= 0."""
    return moments_lags(autocorr(V, 0, axis), autocorr(V, 1, axis), autocorr(V, 2, axis), N, Ts, lam)


def moments_lags(R0, R1, R2, N, Ts=TS, lam=LAM):
    """The estimators of moments() from lags already computed, for instance from a
    filtered time series or a filtered spectrum (lags_from_spectrum)."""
    R0, R1, R2 = np.asarray(R0), np.asarray(R1), np.asarray(R2)
    S = R0 - N
    a1 = np.abs(R1)
    with np.errstate(divide="ignore", invalid="ignore"):
        snr_db = 10 * np.log10(np.where(S > 0, S / N, np.nan)) if np.all(np.asarray(N) > 0) else np.full(np.shape(S), np.nan)
        v = -lam / (4 * np.pi * Ts) * np.angle(R1)
        w = lam / (2 * np.sqrt(2) * np.pi * Ts) * np.sqrt(np.clip(np.log(S / a1), 0, None))
        w = np.where(S > 0, w, np.nan)
        w12 = lam / (2 * np.sqrt(6) * np.pi * Ts) * np.sqrt(np.clip(np.log(a1 / np.abs(R2)), 0, None))
    return dict(R0=R0, R1=R1, R2=R2, S=S, snr_db=snr_db, v=v, w=w, w12=w12)


HYBRID_SVN = 0.08    # normalized width σv/(2va) where the two-way hybrid switches (NB3: R0/R1 and R1/R2 cross near here at 10 dB SNR)


def hybrid(R0, R1, R2, N, Ts=TS, lam=LAM, svn_switch=None):
    """Two-way hybrid width estimator. R1/R2 (Doviak and Zrnić Eq. 6.32) sorts the
    width into narrow or wide, because it does not depend on the noise; narrow
    widths keep the R1/R2 estimate and wide ones take R0/R1 (Eq. 6.27).
    Operational hybrids add more estimators (R1/R3, for one); two show the idea.
    svn_switch: the switching point as σv/(2va) (default HYBRID_SVN).
    Returns the width in m/s (0 where S <= 0, as an operational processor would)."""
    thr = HYBRID_SVN if svn_switch is None else svn_switch
    S = np.asarray(R0) - N
    a1, a2 = np.abs(R1), np.abs(R2)
    with np.errstate(divide="ignore", invalid="ignore"):
        w01 = lam / (2 * np.sqrt(2) * np.pi * Ts) * np.sqrt(np.clip(np.log(S / a1), 0, None))
        w12 = lam / (2 * np.sqrt(6) * np.pi * Ts) * np.sqrt(np.clip(np.log(a1 / a2), 0, None))
    w01 = np.where(S > 0, np.nan_to_num(w01), 0.0)
    w12 = np.nan_to_num(w12)
    return np.where(w12 / (2 * va(lam, Ts)) < thr, w12, w01)


def polarimetric(vh, vv, N_h, N_v, axis=-1, rho="lag0"):
    """Polarimetric estimators for simultaneous H and V samples: ZDR (dB), ΦDP (deg), ρhv.
    ZDR = 10 log10(Ŝh/Ŝv) with each channel's noise subtracted; ΦDP = arg R̂hv(0) with
    R̂hv(0) = mean of V_H*·V_V; ρhv from R̂hv(0) and the two signal powers (rho='lag0',
    Ryzhkov and Zrnić Eqs. 3.33–3.36) or from lag-1 correlations (rho='lag1', see
    rhohv_lag1), which needs no noise power."""
    Sh = autocorr(vh, 0, axis) - N_h
    Sv = autocorr(vv, 0, axis) - N_v
    vh_ = np.moveaxis(np.asarray(vh), axis, -1)
    vv_ = np.moveaxis(np.asarray(vv), axis, -1)
    Rhv = np.mean(np.conj(vh_) * vv_, axis=-1)
    with np.errstate(divide="ignore", invalid="ignore"):
        zdr = 10 * np.log10(Sh / Sv)
        r = np.abs(Rhv) / np.sqrt(Sh * Sv) if rho == "lag0" else rhohv_lag1(vh_, vv_)
    return dict(zdr=zdr, phidp=np.degrees(np.angle(Rhv)), rhohv=r, Rhv=Rhv)


def rhohv_lag1(vh, vv, axis=-1):
    """Lag-1 estimator of ρhv (after Melnikov and Zrnić 2007):
        (|R̂hv(+Ts)| + |R̂hv(−Ts)|) / (2 sqrt(|R̂h(Ts)|·|R̂v(Ts)|)),
    with R̂hv(±Ts) the cross-correlations of V_H and V_V one pulse apart. White noise is
    uncorrelated from pulse to pulse and between channels, so no noise power enters.
    The Doppler decorrelation ρ(Ts) appears in numerator and denominator and cancels."""
    h = np.moveaxis(np.asarray(vh), axis, -1)
    v = np.moveaxis(np.asarray(vv), axis, -1)
    rp = np.abs(np.mean(np.conj(h[..., :-1]) * v[..., 1:], axis=-1))
    rm = np.abs(np.mean(np.conj(h[..., 1:]) * v[..., :-1], axis=-1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return (rp + rm) / (2 * np.sqrt(np.abs(autocorr(h, 1)) * np.abs(autocorr(v, 1))))


def dualpol(vh, vv, N_h, N_v, Ts=TS, lam=LAM, rho="lag0", axis=-1):
    """Reference dual-polarization processor for one or many gates: the elementary
    chain from R̂h(0), R̂h(1), R̂h(2), R̂v(0) and R̂hv(0) (rho='lag1' adds the lag-1
    cross-correlations). Returns a dict with S (H signal power), snr_db, v, w (R0/R1),
    zdr (dB), phidp (deg), rhohv and Rhv. Moments come from the H channel (moments())."""
    m = moments(vh, N_h, Ts, lam, axis)
    p = polarimetric(vh, vv, N_h, N_v, axis, rho)
    return dict(S=m["S"], snr_db=m["snr_db"], v=m["v"], w=m["w"], zdr=p["zdr"],
                phidp=p["phidp"], rhohv=p["rhohv"], Rhv=p["Rhv"])


# Polarimetric accuracies (the WSR-88D dual-polarization requirements):
# variable -> (required SD, SNR in dB, spectrum width in m/s, ρhv, dwell in ms).
BENCH_POL = {"zdr": (0.3, 20.0, 2.0, 0.99, 50.0), "phidp": (2.5, 20.0, 2.0, 0.99, 50.0),
             "rhohv": (0.006, 20.0, 2.0, 0.99, 50.0)}


def pol_sd_theory(M, rho_hv=0.99, sv=2.0, snr_h_db=None, zdr_db=0.0, Ts=TS, lam=LAM, nv_over_nh=1.0):
    """First-order standard deviations of the simultaneous-H/V estimators of Z_H, ZDR,
    ΦDP and ρhv (lag 0, noise subtracted with the correct noise powers).

    The exact covariance of [R̂h(0), R̂v(0), R̂hv(0)] for jointly Gaussian H and V signals
    with a Gaussian spectrum plus independent white noise (Isserlis' theorem) is
    propagated through each estimator, linearized around the true values. For ZDR this
    is Doviak and Zrnić Eq. 6.48 written for simultaneous samples: the signal term of
    var(Ŝh/Ŝv)/(Sh/Sv)² is 2(1 − ρhv²)·var_of_average(M), with noise terms on top.
    Z_H and ZDR are converted to dB as in D&Z Eq. 6.13, σ = 10 log10(1 + SD/mean).
    snr_h_db=None: signal only. Returns dict Z_db, zdr_db, phidp_deg, rhohv, zdr_rel."""
    Sh = 1.0
    Sv = Sh / 10 ** (zdr_db / 10)
    if snr_h_db is None:
        Nh = Nv = 0.0
    else:
        Nh = Sh / 10 ** (snr_h_db / 10)
        Nv = Nh * nv_over_nh
    d = np.arange(-(M - 1), M)
    w = (M - np.abs(d)) / M ** 2
    c = rho_gauss(np.abs(d), sv, Ts, lam)
    dz = (d == 0).astype(float)
    Ch = Sh * c + Nh * dz
    Cv = Sv * c + Nv * dz
    Chv = np.sqrt(Sh * Sv) * rho_hv * c
    vPh, vPv, cPhPv = np.sum(w * Ch ** 2), np.sum(w * Cv ** 2), np.sum(w * Chv ** 2)
    eRR, eRR2 = np.sum(w * Ch * Cv), np.sum(w * Chv ** 2)
    vX, vY = (eRR + eRR2) / 2, (eRR - eRR2) / 2
    cPhX, cPvX = np.sum(w * Chv * Ch), np.sum(w * Chv * Cv)
    # covariance of (Ph, Pv, X) with X = Re R̂hv; Y = Im R̂hv is uncorrelated with them
    Cm = np.array([[vPh, cPhPv, cPhX], [cPhPv, vPv, cPvX], [cPhX, cPvX, vX]])
    X0 = np.sqrt(Sh * Sv) * rho_hv
    g_zdr = np.array([1 / Sh, -1 / Sv, 0.0])                       # ln(Ŝh/Ŝv)
    g_rho = np.array([-rho_hv / (2 * Sh), -rho_hv / (2 * Sv), 1 / np.sqrt(Sh * Sv)])
    zdr_rel = float(np.sqrt(max(g_zdr @ Cm @ g_zdr, 0.0)))
    return dict(Z_db=float(sd_db(np.sqrt(vPh) / Sh)), zdr_db=float(sd_db(zdr_rel)), zdr_rel=zdr_rel,
                phidp_deg=float(np.degrees(np.sqrt(max(vY, 0.0)) / X0)),
                rhohv=float(np.sqrt(max(g_rho @ Cm @ g_rho, 0.0))))


def pol_pulses(var, target, rho_hv=0.99, sv=2.0, snr_h_db=None, zdr_db=0.0, Ts=TS, lam=LAM, M_max=20000):
    """Smallest M for which pol_sd_theory gives SD(var) <= target.
    var: 'Z_db', 'zdr_db', 'phidp_deg' or 'rhohv'. Returns None if M_max is not enough."""
    f = lambda M: pol_sd_theory(int(M), rho_hv, sv, snr_h_db, zdr_db, Ts, lam)[var]
    lo, hi = 2, 4
    while f(hi) > target:
        lo, hi = hi, 2 * hi
        if hi > M_max:
            return None
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if f(mid) <= target else (mid, hi)
    return int(hi if f(lo) > target else lo)


PHIDP_KM = np.arange(20.0, 150.001, 0.25)      # gates of the ΦDP radial (NB4 appendix)


def phidp_radial_truth(delta0_deg=8.0, offset_deg=30.0):
    """True profiles along the ΦDP radial of NB4's appendix (gates PHIDP_KM): a rain
    cell from 35 to 125 km with a core at 62 km. KDP (one way, deg/km) is 0.1 in light
    rain and peaks at 2.6 in the core; ΦDP = offset + 2∫KDP dr. In the hail core a
    backscatter differential phase δ (peak delta0_deg, about 2.5 km wide) adds to the
    measured phase, ΨDP = ΦDP + δ (Bringi and Chandrasekar Eq. 4.65), and ρhv dips to 0.94.
    Returns dict r, kdp, phidp (propagation only), delta, psidp, rhohv, snr_db, rain."""
    r = PHIDP_KM
    rain = (r >= 35) & (r <= 125)
    core = np.exp(-((r - 62) / 5.0) ** 2)
    kdp = np.where(rain, 0.1 + 2.5 * core, 0.0)
    phidp = offset_deg + 2 * np.cumsum(kdp) * (r[1] - r[0])
    delta = delta0_deg * np.exp(-((r - 62) / 1.5) ** 2) * rain
    dbz = np.where(rain, 25 + 25 * core, -np.inf)                       # 25 dBZ rain, 50 dBZ core
    snr = np.where(rain, dbz - ZMIN_50KM - 20 * np.log10(r / 50), -np.inf)
    rho = 0.99 - 0.05 * np.exp(-((r - 62) / 2.0) ** 2)
    return dict(r=r, kdp=kdp, phidp=phidp, delta=delta, psidp=phidp + delta, rhohv=rho, snr_db=snr, rain=rain)


def simulate_phidp_radial(M=M_DEF, delta0_deg=8.0, offset_deg=30.0, zdr_db=1.0, sv=2.0, Ts=TS, lam=LAM, rng=None):
    """H and V time series along the ΦDP radial (phidp_radial_truth), noise power 1 in
    each channel. Returns (vh, vv, truth)."""
    rng = _rng(rng)
    t = phidp_radial_truth(delta0_deg, offset_deg)
    G = t["r"].size
    S = np.where(t["rain"], 10 ** (t["snr_db"] / 10), 0.0)
    sh = simulate(M, 1.0, 5.0, sv, 0.0, Ts, lam, n=G, rng=rng)
    si = simulate(M, 1.0, 5.0, sv, 0.0, Ts, lam, n=G, rng=rng)
    rho = t["rhohv"][:, None]
    vh = np.sqrt(S)[:, None] * sh
    vv = (np.sqrt(S / 10 ** (zdr_db / 10))[:, None] * (rho * sh + np.sqrt(1 - rho ** 2) * si)
          * np.exp(1j * np.radians(t["psidp"]))[:, None])
    return vh + crandn((G, M), rng), vv + crandn((G, M), rng), t


def kdp_ls(phidp_deg, dr_km, L=9, valid=None):
    """Specific differential phase (deg/km, one way) as half the least-squares slope of
    ΦDP over L consecutive gates (Doviak and Zrnić Eqs. 6.61–6.62). ΦDP is unwrapped
    along range first (over the valid gates only). Gates whose window holds an invalid
    gate are NaN. For independent errors of SD σ per gate, SD(KDP) = σ·sqrt(3/(L(L²−1)))/Δr
    (their Eq. 6.63, with the factor 1/2 for one-way KDP)."""
    phi = np.asarray(phidp_deg, float).copy()
    ok = np.isfinite(phi) if valid is None else (np.asarray(valid, bool) & np.isfinite(phi))
    if ok.sum() > 1:
        phi[ok] = np.degrees(np.unwrap(np.radians(phi[ok])))
    phi[~ok] = np.nan
    G, h = phi.size, L // 2
    x = (np.arange(L) - h) * dr_km
    sxx = np.sum(x ** 2)
    out = np.full(G, np.nan)
    for g in range(h, G - h):
        seg = phi[g - h:g + h + 1]
        if np.all(np.isfinite(seg)):
            out[g] = np.sum(x * (seg - seg.mean())) / sxx / 2
    return out, phi


# ----------------------------------------------------------------------------
# Error theory (NB3)
# ----------------------------------------------------------------------------
def _r_model(m, S, v, sv, N, Ts, lam):
    m = np.asarray(m)
    return S * rho_gauss(np.abs(m), sv, Ts, lam) * np.exp(-4j * np.pi * v * m * Ts / lam) + N * (m == 0)


def lag_covariance(M, S=1.0, v=0.0, sv=2.0, N=0.0, Ts=TS, lam=LAM, lags=(0, 1, 2)):
    """Exact second-order statistics of the lag estimators of autocorr()
    (R̂(a) = (1/(M-a)) Σ V*(k) V(k+a)) for a Gaussian-spectrum signal plus white
    noise, from Isserlis' theorem for circular complex Gaussian samples.
    Returns (R, C, P): the means R(a), C[a, b] = E[δa δb*] and P[a, b] = E[δa δb]."""
    lags = list(lags)
    R = np.array([_r_model(a, S, v, sv, N, Ts, lam) for a in lags])
    n = len(lags)
    Cm = np.zeros((n, n), complex)
    Pm = np.zeros((n, n), complex)
    d = np.arange(-(M - 1), M)                       # d = l - k
    for i, a in enumerate(lags):
        for j, b in enumerate(lags):
            cnt = np.clip(np.minimum(M - a - 1, M - b - 1 - d) - np.maximum(0, -d) + 1, 0, None)
            nrm = (M - a) * (M - b)
            Cm[i, j] = np.sum(cnt * _r_model(d, S, v, sv, N, Ts, lam)
                              * np.conj(_r_model(d + b - a, S, v, sv, N, Ts, lam))) / nrm
            Pm[i, j] = np.sum(cnt * _r_model(d + b, S, v, sv, N, Ts, lam)
                              * np.conj(_r_model(d - a, S, v, sv, N, Ts, lam))) / nrm
    return R, Cm, Pm


def moment_sd_theory(M, S=1.0, sv=2.0, N=1.0, Ts=TS, lam=LAM):
    """First-order (perturbation) standard deviations of the reference estimators
    in moments(): S (same units as S), Z_db (dB), v, w (R0/R1) and w12 (R1/R2), in m/s.
    Each estimator is linearized around the true R(0), R(1), R(2) and the exact
    covariance of the lag estimates from lag_covariance() is propagated through it.
    For v this reproduces Doviak and Zrnić Eq. 6.21 (contiguous pairs, M − 1 pairs);
    for the widths it is the perturbation analysis behind Eqs. 6.30a and 6.33. Like
    them it assumes small errors (conditions 6.20) and fails for narrow widths, low
    SNR, small M and spectra that wrap. Z_db uses σZ = 10 log(1 + SD/S), Eq. 6.13.
    N = 0 gives the signal-only case."""
    R, Cm, Pm = lag_covariance(M, S, 0.0, sv, N, Ts, lam)
    comp = [(0, 0), (1, 0), (1, 1), (2, 0), (2, 1)]        # (lag, 0 = real part / 1 = imaginary part)
    X = np.zeros((5, 5))
    for p, (a, ta) in enumerate(comp):
        for q, (b, tb) in enumerate(comp):
            A, B = Cm[a, b], Pm[a, b]
            if ta == 0 and tb == 0:
                X[p, q] = np.real(A + B) / 2
            elif ta == 1 and tb == 1:
                X[p, q] = np.real(A - B) / 2
            elif ta == 0 and tb == 1:
                X[p, q] = (np.imag(B) - np.imag(A)) / 2
            else:
                X[p, q] = (np.imag(Pm[b, a]) - np.imag(Cm[b, a])) / 2
    x0 = np.array([R[0].real, R[1].real, R[1].imag, R[2].real, R[2].imag])
    c01 = lam / (2 * np.sqrt(2) * np.pi * Ts)
    c12 = lam / (2 * np.sqrt(6) * np.pi * Ts)
    fns = {"S": lambda x: x[0] - N,
           "v": lambda x: -lam / (4 * np.pi * Ts) * np.arctan2(x[2], x[1]),
           "w": lambda x: c01 * np.sqrt(max(np.log((x[0] - N) / np.hypot(x[1], x[2])), 0.0)),
           "w12": lambda x: c12 * np.sqrt(max(np.log(np.hypot(x[1], x[2]) / np.hypot(x[3], x[4])), 0.0))}
    h = 1e-6 * x0[0]
    out = {}
    for k, fn in fns.items():
        g = np.array([(fn(x0 + h * e) - fn(x0 - h * e)) / (2 * h) for e in np.eye(5)])
        out[k] = float(np.sqrt(max(g @ X @ g, 0.0)))
    out["Z_db"] = float(sd_db(out["S"] / S))
    return out


def crlb_moments(M, S=1.0, sv=2.0, N=1.0, Ts=TS, lam=LAM):
    """Cramér–Rao bound on the SD of unbiased estimates of v and σv (m/s) and of S,
    from M samples of a Gaussian-spectrum signal in white noise of known power N.
    Uses the Fisher information of a circular complex Gaussian vector,
    F_ij = tr(C⁻¹ ∂C/∂θi C⁻¹ ∂C/∂θj), with θ = (v, σv, S). Returns a dict."""
    m = np.arange(M)
    lag = m[None, :] - m[:, None]                          # C[k, l] = E[V*(k) V(l)] = R(l - k)
    rho = rho_gauss(np.abs(lag), sv, Ts, lam)
    ph = np.exp(-4j * np.pi * 0.0 * lag * Ts / lam)
    Cs = S * rho * ph
    Cfull = Cs + N * np.eye(M)
    dv = Cs * (-4j * np.pi * lag * Ts / lam)
    dsv = Cs * (-16 * (np.pi * Ts / lam) ** 2 * sv * lag ** 2)
    dS = Cs / S
    Ci = np.linalg.inv(Cfull)
    D = [Ci @ d_ for d_ in (dv, dsv, dS)]
    F = np.array([[np.real(np.sum(D[i] * D[j].T)) for j in range(3)] for i in range(3)])
    Fi = np.linalg.inv(F)
    return dict(v=float(np.sqrt(Fi[0, 0])), sv=float(np.sqrt(Fi[1, 1])), S=float(np.sqrt(Fi[2, 2])))


def dwell_calc(lam=LAM, Ts=TS, width="R0/R1", bench=None, z_range_avg=Z_RANGE_AVG, step_deg=1.0,
               M_max=4000):
    """Pulses and dwell time that meet each accuracy of Doviak and Zrnić Table 6.1
    (BENCH) at its stated conditions, from moment_sd_theory (first-order theory).
    width: 'R0/R1' or 'R1/R2'. z_range_avg: independent range samples averaged for Z
    (Table 6.1: 4 or 8), which divides the variance of the power estimate.
    Returns a dict: per variable (M, dwell in ms, SD at that M), the variable that sets
    the dwell, and for 360° at step_deg spacing the rotation rate (deg/s) and the time
    per rotation (s). Same engine as NB7's check table."""
    bench = BENCH if bench is None else bench
    key = {"Z": "Z_db", "v": "v", "sv": "w" if width == "R0/R1" else "w12"}

    def sd(var, M):
        req, snr, sv = bench[var]
        S, N = (1.0, 0.0) if snr is None else (10 ** (snr / 10), 1.0)
        t = moment_sd_theory(int(M), S, sv, N, Ts, lam)
        if var == "Z":
            return float(sd_db(t["S"] / S / np.sqrt(z_range_avg)))
        return t[key[var]]

    out = {}
    for var, (req, snr, sv) in bench.items():
        lo, hi = 3, 3
        while sd(var, hi) > req and hi < M_max:
            lo, hi = hi, min(2 * hi, M_max)
        if sd(var, hi) > req:
            out[var] = dict(M=None, dwell_ms=None, sd=sd(var, hi))
            continue
        while hi - lo > 1:                           # smallest M that meets the requirement
            mid = (lo + hi) // 2
            lo, hi = (lo, mid) if sd(var, mid) <= req else (mid, hi)
        M = hi if sd(var, lo) > req else lo
        out[var] = dict(M=int(M), dwell_ms=M * Ts * 1e3, sd=sd(var, M))
    ok = {k: v for k, v in out.items() if v["M"] is not None}
    lim = max(ok, key=lambda k: ok[k]["M"]) if ok else None
    out["limit"] = lim
    if lim is not None and len(ok) == len(bench):
        dw = ok[lim]["dwell_ms"] * 1e-3
        out["rate_deg_s"] = step_deg / dw
        out["rotation_s"] = 360.0 / step_deg * dw
    else:
        out["rate_deg_s"] = out["rotation_s"] = None
    return out


# ----------------------------------------------------------------------------
# Noise estimation (NB3)
# ----------------------------------------------------------------------------
def noise_rbr(R0, M, R1=None, default=None, block=16, k_flat=2.5, k_weak=3.0, k_white=3.0,
              min_gates=48, n_iter=6):
    """Radial-by-radial noise estimate for one channel: a simplified version of the
    radial-based estimator of Ivić, Curtis and Torres (2013, J. Atmos. Oceanic
    Technol.), which has more criteria. The noise depends on where the beam points
    (Doviak and Zrnić Section 3.5.1), so it is estimated from each radial.

    R0: mean power per gate along one radial (or [n_rad, n_gates], one estimate per
    radial), each the average of M samples. R1 (optional, same shape): the lag-1
    autocorrelation per gate, for the 'noise-like' test. Gates are grouped in blocks;
    a block is kept as noise if
      1. flat:        its power varies from gate to gate no more than noise does
                      (SD/mean below (1/√M)·(1 + k_flat/√(2(block−1)))),
      2. weak:        its mean power is not above the running noise estimate by more
                      than k_weak standard errors of a block mean of noise,
      3. noise-like:  (only if R1 is given) its mean |R1|/R0 is no larger than white
                      noise gives, √(π/(4(M−1))), plus k_white block standard errors.
    Criterion 2 is iterated, starting from the median of the flat blocks.
    If fewer than min_gates gates survive, the estimate fails and default is
    returned (NaN if default is None).
    Returns (N_hat, used, ok): the estimate, a boolean mask of the gates used, and
    whether the estimate succeeded."""
    R0 = np.asarray(R0, float)
    if R0.ndim == 2:
        res = [noise_rbr(R0[i], M, None if R1 is None else np.asarray(R1)[i], default, block,
                         k_flat, k_weak, k_white, min_gates, n_iter) for i in range(R0.shape[0])]
        return (np.array([r[0] for r in res]), np.array([r[1] for r in res]), np.array([r[2] for r in res]))
    nb = R0.size // block
    P = R0[:nb * block].reshape(nb, block)
    mean = P.mean(1)
    flat = P.std(1, ddof=1) / mean < (1 / np.sqrt(M)) * (1 + k_flat / np.sqrt(2 * (block - 1)))
    keep = flat.copy()
    if R1 is not None:
        r1 = (np.abs(np.asarray(R1))[:nb * block] / np.maximum(R0[:nb * block], 1e-30)).reshape(nb, block)
        mu = np.sqrt(np.pi / (4 * (M - 1)))
        sd = np.sqrt((4 - np.pi) / (4 * (M - 1))) / np.sqrt(block)
        keep &= r1.mean(1) < mu + k_white * sd
    if keep.sum() == 0:
        return (np.nan if default is None else float(default)), np.zeros(R0.size, bool), False
    N_hat = float(np.median(mean[keep]))
    for _ in range(n_iter):
        sel = keep & (mean < N_hat * (1 + k_weak / np.sqrt(M * block)))
        if sel.sum() == 0:
            break
        N_hat = float(mean[sel].mean())
    used = np.zeros(R0.size, bool)
    used[:nb * block] = np.repeat(sel, block)
    if used.sum() < min_gates:
        return (np.nan if default is None else float(default)), used, False
    return N_hat, used, True


RADIAL_KM = np.arange(0.25, 150.001, 0.25)      # gates of the simulated radial (NB3 widget 1)


def simulate_radial(M=M_DEF, snr_weak=3.0, sv_weak=2.0, offset_db=0.0, rain_everywhere=False,
                    rain_end_db=-8.0, channel="H", zdr_db=1.0, Ts=TS, lam=LAM, rng=None):
    """One radial of time series (gates RADIAL_KM, M pulses) for the noise widget.
    Along range: ground clutter to 12 km, a convective cell near 55 km (52 dB peak SNR,
    σv = 3 m/s), a weak echo from 80 to 110 km (SNR snr_weak, width sv_weak), and
    clear air beyond, or, with rain_everywhere, light rain (σv = 1.5 m/s) in every
    gate past 12 km, its SNR falling from +12 dB to rain_end_db at 150 km.
    The calibrated noise power is 1. The true noise is offset_db above it; channel
    'V' adds 0.25 dB of receiver noise and divides the weather power by ZDR.
    Returns (V, N_true, N_cal)."""
    rng = _rng(rng)
    r = RADIAL_KM
    G = r.size
    N_cal = 1.0
    N = N_cal * 10 ** (offset_db / 10) * (10 ** 0.025 if channel == "V" else 1.0)
    k = 1.0 if channel == "H" else 10 ** (-zdr_db / 10)
    V = np.sqrt(N) * crandn((G, M), rng)
    comps = [(r <= 12, 10 ** ((30 + 20 * np.exp(-r / 4)) / 10), 0.0, SIGMA_C, 1.0),
             (np.abs(r - 55) < 12, 10 ** (52 * np.exp(-((r - 55) / 5) ** 2) / 10) - 1, 8.0, 3.0, k),
             ((r >= 80) & (r < 110), np.full(G, 10 ** (snr_weak / 10)), -5.0, sv_weak, k)]
    if rain_everywhere:
        comps.append((r > 12, 10 ** ((12 + (rain_end_db - 12) * (r - 12) / (r[-1] - 12)) / 10), 3.0, 1.5, k))
    for mask, S, v, sv, kk in comps:
        n = int(mask.sum())
        if n:
            V[mask] += np.sqrt(kk * S[mask])[:, None] * simulate(M, 1.0, v, sv, 0.0, Ts, lam, n=n, rng=rng)
    return V, N, N_cal


# ----------------------------------------------------------------------------
# Spectra (NB2)
# ----------------------------------------------------------------------------
def wrap(v, va_=VA):
    """Fold velocities into [-va, va)."""
    return (np.asarray(v) + va_) % (2 * va_) - va_


def vel_axis(M, Ts=TS, lam=LAM):
    """Velocities of the M DFT bins in ascending order, and the index that sorts
    np.fft order into that order (v = -λ f / 2)."""
    v = -lam * np.fft.fftfreq(M, Ts) / 2
    order = np.argsort(v, kind="stable")
    return v[order], order


def periodogram(V, Ts=TS, lam=LAM, win="rect"):
    """Periodogram along the last axis, as power per bin on an ascending velocity
    axis: P(k) = |DFT(w·V)|² / M², so the bins add up to the mean power of w·V
    (window normalized to Σw² = M, which preserves the mean power).
    White noise of power N puts N/M in every bin. Returns (vel, P)."""
    V = np.asarray(V)
    M = V.shape[-1]
    vel, order = vel_axis(M, Ts, lam)
    P = np.abs(np.fft.fft(V * window(win, M), axis=-1)) ** 2 / M ** 2
    return vel, P[..., order]


def expected_periodogram(comps, N, M, Ts=TS, lam=LAM, win="rect"):
    """Ensemble mean of periodogram() for a sum of Gaussian components (S, v, sv)
    plus white noise N: Σ_l c_w(l) R(l) e^{-j2πkl/M} / M², with c_w the window's
    lag product. This is the true spectrum seen through the window."""
    w = window(win, M)
    lags = np.arange(-(M - 1), M)
    cw = np.array([np.sum(w[:M - abs(l)] * w[abs(l):]) for l in lags])
    R = sum(S_ * rho_gauss(np.abs(lags), sv_, Ts, lam) * np.exp(-4j * np.pi * v_ * lags * Ts / lam)
            for S_, v_, sv_ in comps)
    R = R + N * (lags == 0)
    k = np.arange(M)
    P = np.real(np.exp(-2j * np.pi * np.outer(k, lags) / M) @ (cw * R)) / M ** 2
    vel, order = vel_axis(M, Ts, lam)
    return vel, P[order]


def spectral_moments(P, vel, va_=VA, noise_bin=0.0, recenter=True):
    """Power, mean velocity and width from spectral bins (last axis).
    noise_bin is subtracted first (negative bins set to 0). With recenter=True the
    velocities are measured from the peak bin and wrapped into ±va, the usual
    frequency-domain practice; with recenter=False the sums run over the Nyquist
    interval exactly as the textbook formula reads.
    Returns (P_sum, v, w)."""
    P = np.clip(np.atleast_2d(P) - noise_bin, 0, None)
    tot = P.sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        if recenter:
            vp = vel[np.argmax(P, axis=-1)]
            d = wrap(vel[None, :] - vp[:, None], va_)
        else:
            vp = np.zeros(P.shape[0])
            d = np.broadcast_to(vel, P.shape)
        dv = np.sum(d * P, -1) / tot
        w = np.sqrt(np.sum((d - dv[:, None]) ** 2 * P, -1) / tot)
    return tot, wrap(vp + dv, va_), w


def true_moments(comps):
    """Power, mean velocity and width of a sum of Gaussian components (S, v, sv),
    ignoring aliasing."""
    P = sum(c[0] for c in comps)
    v = sum(c[0] * c[1] for c in comps) / P
    w = np.sqrt(sum(c[0] * (c[2] ** 2 + (c[1] - v) ** 2) for c in comps) / P)
    return P, v, w


# ----------------------------------------------------------------------------
# Windows
# ----------------------------------------------------------------------------
WINDOWS = ("rect", "hamming", "hann", "blackman", "blackman-nuttall")   # least to most aggressive
# names shown in dropdowns, legends and readouts (the keys above are what the functions take)
WINDOW_LABELS = {"rect": "rectangular", "hamming": "Hamming", "hann": "Hann", "blackman": "Blackman",
                 "blackman-nuttall": "Blackman–Nuttall"}


def window(name, M):
    """Data window normalized so that Σ w^2 = M ('rect', 'hamming', 'hann', 'blackman',
    'blackman-nuttall'; symmetric forms)."""
    n = np.arange(M)
    x = 2 * np.pi * n / (M - 1) if M > 1 else np.zeros(1)
    w = {"rect": np.ones(M),
         "hann": 0.5 - 0.5 * np.cos(x),
         "hamming": 0.54 - 0.46 * np.cos(x),
         "blackman": 0.42 - 0.5 * np.cos(x) + 0.08 * np.cos(2 * x),
         "blackman-nuttall": (0.3635819 - 0.4891775 * np.cos(x) + 0.1365995 * np.cos(2 * x)
                              - 0.0106411 * np.cos(3 * x))}[name.lower()]
    return w * np.sqrt(M / np.sum(w ** 2))


def window_meff(w):
    """Effective number of samples of a window for independent samples: (Σw²)² / Σw⁴."""
    w = np.asarray(w)
    return float(np.sum(w ** 2) ** 2 / np.sum(w ** 4))


def window_sigma0(name, M, Ts=TS, lam=LAM, L=1 << 16):
    """Width (m/s) that a data window alone adds to a spectral width estimate
    (Doviak and Zrnić Eq. 6.35): σ0² = ∫ v²|D(v)|² dv / ∫ |D(v)|² dv over ±va, with
    D the window's transform. For spectra wide compared with the bin spacing, the
    expected spectral width is close to sqrt(σv² + σ0²)."""
    D2 = np.abs(np.fft.fft(window(name, M), L)) ** 2
    v = -lam * np.fft.fftfreq(L, Ts) / 2
    return float(np.sqrt(np.sum(v ** 2 * D2) / np.sum(D2)))


# ----------------------------------------------------------------------------
# Range weighting function and radar equation
# ----------------------------------------------------------------------------
def rwf(tau=TAU, b6tau=B6TAU, n=200):
    """Rectangular pulse of width tau through a Gaussian receiver filter with
    6-dB bandwidth B6 = b6tau/tau.
    Returns dict: r (m, offset from the gate center), W2 (|W(r)|², peak 1),
    r6 (6-dB width, m), sw (distributed-target SNR factor ∫|W|²/∫|h|²),
    sp (point-target SNR factor max|W|²/∫|h|²), t, w (amplitude, for correlations)."""
    dt = tau / n
    t = np.arange(-6 * tau, 6 * tau, dt)
    a = 4 * np.log(2) / (b6tau / tau) ** 2
    h = np.exp(-np.pi ** 2 * t ** 2 / a)
    w = np.convolve((np.abs(t) <= tau / 2).astype(float), h, "same") * dt
    eh = np.sum(h ** 2) * dt
    W2 = w ** 2 / w.max() ** 2
    r = C * t / 2
    return dict(r=r, W2=W2, r6=float(np.ptp(r[W2 >= 0.25])),
                sw=float(np.sum(w ** 2) * dt / eh), sp=float(w.max() ** 2 / eh), t=t, w=w)


_REF = rwf()
_TH = np.radians(BEAM_DEG)
# SNR of a 1 m² point target at 50 km on the reference radar, from the ratio of the
# radar equation to the weather radar equation (beam-filling, Gaussian beam) with
# losses set by ZMIN_50KM. The receiver filter costs the two targets different
# amounts: the weather echo loses the finite-bandwidth loss l_r (Doviak and Zrnić
# Eq. 4.15 and Fig. 4.8: 2.3 dB at B6τ = 1), the point target the drop in the peak of
# its filtered pulse. Their ratio is max|W|²·τ / ∫|W|²dt, the last term below.
_PT_OVER_WX_DB = 10 * np.log10((LAM ** 4 * 1024 * np.log(2)) /
                               ((4 * np.pi) ** 3 * np.pi ** 3 * _TH ** 2 * C * TAU * K2 * 1e-18 * 50e3 ** 2))
_LOSS_RATIO_DB = 10 * np.log10(_REF["sp"] * TAU / _REF["sw"])
PT_SNR_50KM = -ZMIN_50KM + _PT_OVER_WX_DB + _LOSS_RATIO_DB


def snr_weather(dbz, r_km, tau=TAU, b6tau=B6TAU, beam_deg=BEAM_DEG):
    """SNR (dB) of a beam-filling echo of reflectivity dbz at range r_km.
    Antenna gain follows the beamwidth (narrower beam = larger dish)."""
    sw = rwf(tau, b6tau)["sw"]
    return (dbz - ZMIN_50KM - 20 * np.log10(np.asarray(r_km) / 50) + 10 * np.log10(sw / _REF["sw"])
            - 20 * np.log10(beam_deg / BEAM_DEG))


def snr_point(sigma_m2, r_km, tau=TAU, b6tau=B6TAU, beam_deg=BEAM_DEG):
    """SNR (dB) of a point target of cross section sigma_m2 at the beam center."""
    sp = rwf(tau, b6tau)["sp"]
    return (10 * np.log10(sigma_m2) + PT_SNR_50KM - 40 * np.log10(np.asarray(r_km) / 50)
            + 10 * np.log10(sp / _REF["sp"]) - 40 * np.log10(beam_deg / BEAM_DEG))


def dbz_from_snr(snr_db, r_km, zcal_db=ZMIN_50KM):
    """Reflectivity of a beam-filling echo from its SNR (zcal_db: dBZ for 0 dB SNR at 50 km)."""
    return np.asarray(snr_db) + 20 * np.log10(np.asarray(r_km) / 50) + zcal_db


# ----------------------------------------------------------------------------
# Geometry
# ----------------------------------------------------------------------------
def beam_height(r_km, elev_deg, ke=4 / 3, a_km=6371.0):
    """Beam-center height (km) under the effective-Earth-radius model."""
    Re = ke * a_km
    r = np.asarray(r_km)
    return np.sqrt(r ** 2 + Re ** 2 + 2 * r * Re * np.sin(np.radians(elev_deg))) - Re


def rotation_width(rate_deg_s, beam_deg=BEAM_DEG, lam=LAM):
    """Spectrum width (m/s) that antenna rotation gives a stationary target
    (Doviak and Zrnić): α λ sqrt(ln 2) / (2π θ1)."""
    return np.radians(rate_deg_s) * lam * np.sqrt(np.log(2)) / (2 * np.pi * np.radians(beam_deg))


# ----------------------------------------------------------------------------
# Ground clutter (NB5)
# ----------------------------------------------------------------------------
PHASE_NOISE_DBC = -63.0     # transmitter phase noise in NB5: white, this far below the clutter power
CENSOR_LIMIT_DB = 55.0      # dB-for-dB censoring: the clutter suppression the processor is trusted with
CENSOR_THR_DB = 3.5         # SNR threshold for velocity data (dB)
NOTCH_MARGIN_DB = 0.0       # clutter leakage outside the notch must sit this far below the noise


def simulate_clutter(M, C=1.0, sc=SIGMA_C, pn_dbc=None, Ts=TS, lam=LAM, n=1, rng=None):
    """Ground clutter: a Gaussian spectrum at 0 m/s of width sc and power C. With pn_dbc,
    the transmitter's phase noise adds white noise of power C·10^(pn_dbc/10): random
    pulse-to-pulse phase jitter spreads that share of the clutter over every Doppler bin."""
    rng = _rng(rng)
    x = simulate(M, C, 0.0, sc, 0.0, Ts, lam, n, rng)
    if pn_dbc is not None and C > 0:
        x = x + np.sqrt(C * 10 ** (pn_dbc / 10)) * crandn((n, M), rng)
    return x


_CANCEL_GAIN = {1: 2.0, 2: 6.0, 3: 20.0}        # Σh² of the 2-, 3- and 4-pulse cancellers


def canceller(V, order=1):
    """MTI pulse canceller along the last axis: order 1 is the two-pulse canceller
    y(m) = x(m) − x(m−1), order 2 the three-pulse canceller (two in cascade). The output
    has M − order samples and is scaled so that white noise keeps its power."""
    y = np.asarray(V)
    for _ in range(order):
        y = np.diff(y, axis=-1)
    return y / np.sqrt(_CANCEL_GAIN[order])


def canceller_response(vel, order=1, Ts=TS, lam=LAM):
    """Power gain of canceller() at velocity vel (white-noise gain 1)."""
    f = -2 * np.asarray(vel) / lam
    return (2 * np.sin(np.pi * f * Ts)) ** (2 * order) / _CANCEL_GAIN[order]


def _poly_basis(M, order):
    t = np.linspace(-1, 1, M)
    Q, _ = np.linalg.qr(np.vander(t, order + 1, increasing=True))
    return Q                                            # M × (order+1), orthonormal columns


def regression_filter(V, order=2):
    """Polynomial regression clutter filter along the last axis: subtract the
    least-squares fit of a polynomial of degree `order` in pulse number (a slowly
    varying clutter phasor), then scale so that white noise keeps its power."""
    V = np.asarray(V)
    M = V.shape[-1]
    Q = _poly_basis(M, order)
    y = V - (V @ Q) @ Q.T
    return y * np.sqrt(M / (M - order - 1))


def regression_response(vel, M, order=2, Ts=TS, lam=LAM):
    """Average power gain of regression_filter() for a sinusoid at velocity vel."""
    Q = _poly_basis(M, order)
    m = np.arange(M)
    E = np.exp(-4j * np.pi * np.outer(np.atleast_1d(vel), m) * Ts / lam)
    out = E - (E @ Q) @ Q.T
    return np.mean(np.abs(out) ** 2, -1) * M / (M - order - 1)


def clutter_shape(M, win, sc=SIGMA_C, Ts=TS, lam=LAM):
    """Expected periodogram of unit-power clutter (width sc) seen through the window,
    on the ascending velocity axis of periodogram(); it sums to 1."""
    _, P = expected_periodogram([(1.0, 0.0, sc)], 0.0, M, Ts, lam, win)
    return P / P.sum()


def _shape_env(M, win, sc, Ts, lam):
    """Envelope of clutter_shape: env[j] = largest bin at circular distance ≥ j from 0 m/s."""
    sh = clutter_shape(M, win, sc, Ts, lam)
    vel, _ = vel_axis(M, Ts, lam)
    c0 = int(np.argmin(np.abs(vel)))
    i = np.arange(M)
    d = np.minimum(np.abs(i - c0), M - np.abs(i - c0))
    env = np.array([sh[d >= j].max() for j in range(M // 2 + 1)])
    return sh, env, d


def notch_halfwidth(cnr_db, M, win, sc=SIGMA_C, Ts=TS, lam=LAM, margin_db=None):
    """Half-width (bins on each side of 0 m/s) of the notch needed to remove clutter
    whose total power is cnr_db above the noise, seen through window win: every bin
    outside the notch must hold less expected clutter power than noise (N/M per bin).
    margin_db: how far below the noise the leakage must fall (default NOTCH_MARGIN_DB).
    Returns −1 where no bin rises above the noise. Works on arrays of cnr_db."""
    _, env, _ = _shape_env(M, win, sc, Ts, lam)
    mg = NOTCH_MARGIN_DB if margin_db is None else margin_db
    thr = 1.0 / (M * 10 ** ((np.asarray(cnr_db, float) + mg) / 10))
    k = np.sum(env[None, 1:] > np.atleast_1d(thr)[:, None], axis=1)
    k = np.where(env[0] > np.atleast_1d(thr), k, -1)
    return k if np.ndim(cnr_db) else int(k[0])


_MAINLOBE = {}


def mainlobe_width(win, M, sc=SIGMA_C, Ts=TS, lam=LAM):
    """Width (m/s) of the Gaussian that stands for clutter seen through window win: the
    clutter's width sc and the window's own width (window_sigma0), in quadrature."""
    key = (win, M, sc, Ts, lam)
    if key not in _MAINLOBE:
        _MAINLOBE[key] = float(np.hypot(sc, window_sigma0(win, M, Ts, lam)))
    return _MAINLOBE[key]


def choose_window(cnr_db, M, sc=SIGMA_C, Ts=TS, lam=LAM, windows=WINDOWS, margin_db=None):
    """Adaptive window selection (the idea behind CLEAN-AP's window choice): the window
    that needs the narrowest notch at this clutter-to-noise ratio; among windows that
    tie, the least aggressive one, since a taper costs effective samples.
    Returns a window name (or an array of names for an array of cnr_db)."""
    ks = np.array([np.atleast_1d(notch_halfwidth(cnr_db, M, w, sc, Ts, lam, margin_db)) for w in windows])
    best = np.argmin(ks, axis=0)                   # argmin returns the first, least aggressive, on ties
    names = np.array(windows)[best]
    return names if np.ndim(cnr_db) else str(names[0])


def lags_from_spectrum(P, win, Ts=TS, lam=LAM):
    """R̂(0), R̂(1), R̂(2) from a (filtered) periodogram on the ascending velocity axis, as
    periodogram() returns it: the inverse DFT gives the circular autocorrelation of the
    windowed samples, and each lag is divided by the window's lag product so that the
    window does not bias the width. Returns (R0, R1, R2)."""
    P = np.asarray(P)
    M = P.shape[-1]
    _, order = vel_axis(M, Ts, lam)
    Pf = np.empty_like(P)
    Pf[..., order] = P
    c = np.conj(np.fft.fft(Pf, axis=-1)) * M           # Σ_m x*(m) x(m+l), circular, x = w·V
    w = window(win, M)
    cw = [np.sum(w[:M - l] * w[l:]) for l in range(3)]
    return c[..., 0].real / cw[0], c[..., 1] / cw[1], c[..., 2] / cw[2]


def _gmap_fill(P, mask, nb, vel, va_, dv, n_iter=20, tol_db=0.2):
    """Gaussian reconstruction of the notched bins (GMAP-style). Put the noise level in
    the notch; from the noise-subtracted spectrum estimate the power, the mean velocity
    and the width (the width from the bins within three widths of the mean); put a
    Gaussian with those moments (plus noise) in the notch; repeat until the power changes
    by less than tol_db."""
    Pr = np.where(mask, nb, P)
    pw_old = None
    for _ in range(n_iter):
        S = Pr - nb                                    # not clipped, so noise averages out
        Sc = np.clip(S, 0, None)
        vm = va_ / np.pi * np.angle(np.sum(Sc * np.exp(1j * np.pi * vel / va_), -1, keepdims=True))
        d = wrap(vel - vm, va_)
        sw = np.full(vm.shape, 4 * dv)
        for _ in range(2):
            Sn = np.where(np.abs(d) <= 3 * np.maximum(sw, dv), S, 0)
            sw = np.sqrt(np.clip(np.sum(Sn * d ** 2, -1, keepdims=True)
                                 / np.maximum(Sn.sum(-1, keepdims=True), 1e-30), (dv / 2) ** 2, None))
        g = np.exp(-d ** 2 / (2 * sw ** 2))
        g = g / g.sum(-1, keepdims=True)
        pw = np.maximum(S.sum(-1, keepdims=True), 0)
        Pr = np.where(mask, pw * g + nb, P)
        if pw_old is not None and np.all(np.abs(10 * np.log10(np.maximum(pw, 1e-30) / np.maximum(pw_old, 1e-30))) < tol_db):
            break
        pw_old = pw
    return Pr


def clutter_filter(V, N, method="gmap", win="blackman", order=2, sc=SIGMA_C, Ts=TS, lam=LAM,
                   min_halfwidth=1, n_iter=20, margin_db=None):
    """Reference ground-clutter filters, along the last axis of V (any leading shape).

    method:
      'none'        no filter
      'canceller'   MTI pulse canceller of the given order (1: two-pulse)
      'regression'  polynomial regression filter of the given order
      'notch'       spectral notch: window, DFT, set the clutter bins to the noise level
      'gmap'        GMAP-style: the same notch, then a Gaussian with the power, mean and
                    width of the rest of the spectrum fills it (iterated)
      'adaptive'    the same fill, with the window chosen per dwell from the clutter-to-noise
                    ratio (choose_window), the idea CLEAN-AP's window choice is built on
    The clutter power comes from the three bins around 0 m/s, so weather near 0 m/s is taken
    for clutter, as in practice. For 'notch' and 'gmap' the notch holds the bins where a
    Gaussian with that power and the width mainlobe_width() stands above the noise. That
    covers the window's main lobe and trusts its sidelobes, so leakage from very strong
    clutter stays behind. (Until 0.7.2 it was as wide as the leakage, like 'adaptive', which
    put the Z bias near 0 m/s far outside what the WSR-88D allows.) For 'adaptive' it
    comes from notch_halfwidth: every bin where the leakage stands above the noise.
    Returns a dict: R0, R1, R2 after filtering (feed them to moments_lags with N), and for
    the spectral methods vel, P (periodogram), Pf (filtered), mask (notched bins), k (notch
    half-width per dwell, −1 = no notch) and win (window per dwell)."""
    V = np.asarray(V)
    lead = V.shape[:-1]
    M = V.shape[-1]
    X = V.reshape(-1, M)
    out = {}
    if method == "none":
        R = [autocorr(X, l) for l in range(3)]
    elif method == "canceller":
        Y = canceller(X, order)
        R = [autocorr(Y, l) for l in range(3)]
    elif method == "regression":
        Y = regression_filter(X, order)
        R = [autocorr(Y, l) for l in range(3)]
    elif method in ("notch", "gmap", "adaptive"):
        vel, _ = vel_axis(M, Ts, lam)
        va_ = va(lam, Ts)
        dv = 2 * va_ / M
        nb = N / M
        if method == "adaptive":
            cnr = 10 * np.log10(np.maximum(autocorr(X, 0) - N, 1e-12 * N) / N)
            wins = choose_window(cnr, M, sc, Ts, lam, margin_db=margin_db)
        else:
            wins = np.full(X.shape[0], win)
        P = np.empty((X.shape[0], M))
        Pf = np.empty_like(P)
        mask = np.zeros_like(P, bool)
        k = np.full(X.shape[0], -1)
        R = [np.empty(X.shape[0]), np.empty(X.shape[0], complex), np.empty(X.shape[0], complex)]
        for wn in np.unique(wins):
            sel = wins == wn
            _, Pw = periodogram(X[sel], Ts, lam, wn)
            sh, env, d = _shape_env(M, wn, sc, Ts, lam)
            c3 = d <= 1
            mg = 10 ** ((NOTCH_MARGIN_DB if margin_db is None else margin_db) / 10)
            P3 = np.maximum(Pw[:, c3].sum(-1) - c3.sum() * nb, 0) * mg
            if method == "adaptive":                       # as wide as the leakage above the noise
                thr = nb / np.maximum(P3 / sh[c3].sum(), 1e-30)
                kk = np.sum(env[None, 1:] > thr[:, None], axis=1)
                kk = np.where(env[0] > thr, np.maximum(kk, min_halfwidth), -1)
            else:                                          # as wide as a Gaussian main lobe above the noise
                sg = mainlobe_width(wn, M, sc, Ts, lam)
                A = P3 / np.exp(-(d[c3] * dv) ** 2 / (2 * sg ** 2)).sum()
                kk = np.floor(sg * np.sqrt(2 * np.log(np.maximum(A / nb, 1.0))) / dv).astype(int)
                kk = np.where(A > nb, np.maximum(kk, min_halfwidth), -1)
            kk = np.minimum(kk, M // 2 - 2)
            mk = d[None, :] <= kk[:, None]
            if method == "notch":
                Pfw = np.where(mk, nb, Pw)
            else:
                Pfw = _gmap_fill(Pw, mk, nb, vel, va_, dv, n_iter)
            r0, r1, r2 = lags_from_spectrum(Pfw, wn, Ts, lam)
            P[sel], Pf[sel], mask[sel], k[sel] = Pw, Pfw, mk, kk
            R[0][sel], R[1][sel], R[2][sel] = r0, r1, r2
        out.update(vel=vel, P=P.reshape(lead + (M,)), Pf=Pf.reshape(lead + (M,)),
                   mask=mask.reshape(lead + (M,)), k=k.reshape(lead), win=wins.reshape(lead))
    else:
        raise ValueError(f"unknown method {method!r}")
    out.update(R0=np.asarray(R[0]).reshape(lead), R1=np.asarray(R[1]).reshape(lead),
               R2=np.asarray(R[2]).reshape(lead))
    return out


def dualpol_notch(vh, vv, mask, N_h, N_v, win="blackman"):
    """Polarimetric variables after the same notch in both channels, with nothing put back in
    its place: powers and cross-correlation are summed over the DFT bins outside mask
    ([..., M], ascending velocity, as clutter_filter returns it). Returns dict zdr, phidp, rhohv."""
    M = vh.shape[-1]
    w = window(win, M)
    _, order = vel_axis(M)
    Fh, Fv = (np.fft.fft(np.asarray(x) * w, axis=-1)[..., order] / M for x in (vh, vv))
    keep = ~np.asarray(mask)
    n = keep.sum(-1)
    Sh = np.sum(np.abs(Fh) ** 2 * keep, -1) - n * N_h / M
    Sv = np.sum(np.abs(Fv) ** 2 * keep, -1) - n * N_v / M
    R = np.sum(np.conj(Fh) * Fv * keep, -1)
    ok = (Sh > 0) & (Sv > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return dict(zdr=np.where(ok, 10 * np.log10(np.where(ok, Sh, 1) / np.where(ok, Sv, 1)), np.nan),
                    phidp=np.degrees(np.angle(R)),
                    rhohv=np.where(ok, np.abs(R) / np.sqrt(np.where(ok, Sh * Sv, 1)), np.nan))


def cpa(V, axis=-1):
    """Clutter phase alignment |Σ V(m)| / Σ |V(m)|: near 1 when the phase hardly changes
    from pulse to pulse (a stationary target), small for noise and moving weather."""
    V = np.moveaxis(np.asarray(V), axis, -1)
    return np.abs(V.sum(-1)) / np.maximum(np.abs(V).sum(-1), 1e-30)


def censor_dbfordb(S_filtered, P_unfiltered, N, limit_db=CENSOR_LIMIT_DB, thr_db=CENSOR_THR_DB):
    """dB-for-dB censoring after the clutter filter. The noise level used for the SNR
    threshold rises with the unfiltered signal power, N' = N + P_u·10^(−limit_db/10),
    because a filter can't be trusted to remove more than limit_db of clutter (phase
    noise, leakage). A gate is kept if S_filtered > N'·10^(thr_db/10).
    Returns (keep, N_adjusted)."""
    Na = N + np.asarray(P_unfiltered) * 10 ** (-limit_db / 10)
    return np.asarray(S_filtered) > Na * 10 ** (thr_db / 10), Na


# ----------------------------------------------------------------------------
# Range and velocity ambiguities (NB6)
# ----------------------------------------------------------------------------
TS_SZ = 0.78e-3             # short PRT of the overlay and phase-coding examples (va = 34.3 m/s at S band)
N_BEFORE = 4                # pulses before the dwell kept in a phase-code array (phase_code)


def ra(Ts=TS):
    """Unambiguous range cTs/2 (m)."""
    return C * Ts / 2


def overlay_r1(comps, Ts=TS, lam=LAM, lag=1):
    """Expected R(lag) of overlaid Gaussian echoes comps = [(S, v, sv), ...]. The echoes come
    from different scatterers, so they are uncorrelated and their autocorrelations add."""
    return sum(S * rho_gauss(lag, sv, Ts, lam) * np.exp(-4j * np.pi * v * lag * Ts / lam) for S, v, sv in comps)


def overlay_bias(ratio_db, v_s, v_w, sv=4.0, sv_w=None, Ts=TS, lam=LAM):
    """Expected bias (m/s) of the pulse-pair velocity of the stronger of two overlaid echoes,
    ratio_db above the weaker, from the composite R(1) (no estimation noise). Arrays work."""
    r = 10 ** (np.asarray(ratio_db, float) / 10)
    R1 = overlay_r1([(r, v_s, sv), (1.0, v_w, sv if sv_w is None else sv_w)], Ts, lam)
    return wrap(-lam / (4 * np.pi * Ts) * np.angle(R1) - v_s, va(lam, Ts))


def batch_classify(snr_trips_db, thr_db=3.5, t_over_db=5.0):
    """Range unfolding with long-PRT powers (batch mode, or the surveillance scan of a split cut).
    snr_trips_db: [n_trips, n_gates], the SNR (dB) each trip has on its own at each short-PRT
    gate, from the long-PRT powers. Returns (cls, trip) per gate:
      cls 0 no significant echo, 1 = A (first trip only), 2 = B (one folded trip, not overlaid),
          3 = C recovered (the strongest exceeds the next strongest by t_over_db),
          4 = C censored (overlaid within t_over_db: \"purple haze\");
      trip: index (0 = first trip) of the trip whose moments are reported, −1 for none."""
    P = np.atleast_2d(np.asarray(snr_trips_db, float))
    n_sig = np.sum(P > thr_db, 0)
    order = np.argsort(-P, axis=0)
    first = np.take_along_axis(P, order[:1], 0)[0]
    second = np.take_along_axis(P, order[1:2], 0)[0] if P.shape[0] > 1 else np.full(P.shape[1], -np.inf)
    top = order[0]
    cls = np.zeros(P.shape[1], int)
    cls[(n_sig == 1) & (top == 0)] = 1
    cls[(n_sig == 1) & (top > 0)] = 2
    cls[(n_sig >= 2) & (first - second >= t_over_db)] = 3
    cls[(n_sig >= 2) & (first - second < t_over_db)] = 4
    return cls, np.where(np.isin(cls, (1, 2, 3)), top, -1)


def phase_code(M, kind="sz", n=8, Mc=64, rng=None, n_before=N_BEFORE):
    """Transmitted (switching) phases ψ in radians for pulses −n_before … M−1 (array index i is
    pulse i − n_before).
      'sz'      the SZ(n/Mc) code of Sachidananda and Zrnić: the modulation code
                ψ(m) − ψ(m−1) = nπm²/Mc, which for SZ(8/64) repeats every 8 pulses
      'random'  independent uniform phases (a random code)
      'none'    no code (all zeros)"""
    k = np.arange(-n_before, M)
    if kind == "sz":
        return np.cumsum(n * np.pi * k.astype(float) ** 2 / Mc)
    if kind == "random":
        return 2 * np.pi * _rng(rng).random(k.size)
    return np.zeros(k.size)


def trip_phase(psi, trip, M, n_before=N_BEFORE):
    """ψ(m − trip + 1) for m = 0 … M−1: the transmitted phase an echo from trip `trip` (1 = first)
    carries in the samples after pulse m, since it left the radar trip − 1 pulses earlier.
    psi may hold one code per dwell along its leading axes (codes on the last axis)."""
    s = n_before - (trip - 1)
    return np.asarray(psi)[..., s:s + M]


def simulate_trips(M, trips, N=1.0, psi=None, Ts=TS, lam=LAM, n=1, rng=None, parts=False):
    """Received samples holding overlaid echoes from several trips, with a phase code.
    trips: list of (trip, S, v, sv), trip 1 = first trip. Each echo is a simulate() series
    multiplied by exp(jψ) of the pulse that produced it. psi: from phase_code (None: no code).
    Returns V [n, M], plus each trip's own (coded) contribution if parts=True."""
    rng = _rng(rng)
    psi = np.zeros(M + N_BEFORE) if psi is None else psi
    each = [simulate(M, S, v, sv, 0.0, Ts, lam, n, rng) * np.exp(1j * trip_phase(psi, k, M)) for k, S, v, sv in trips]
    V = sum(each) + (np.sqrt(N) * crandn((n, M), rng) if N > 0 else 0)
    return (V, each) if parts else V


def cohere(V, psi, trip):
    """Remove the phase code of trip `trip`: that trip's echo becomes coherent again and the
    other trips stay modulated."""
    V = np.asarray(V)
    return V * np.exp(-1j * trip_phase(psi, trip, V.shape[-1]))


def sz_notch_mask(v_center, M, notch=0.75, Ts=TS, lam=LAM):
    """Boolean mask (ascending velocity bins, as periodogram() returns them) of the round(notch·M)
    bins closest to v_center, measured around the Nyquist circle. v_center: scalar or array."""
    vel, _ = vel_axis(M, Ts, lam)
    vc = np.atleast_1d(np.asarray(v_center, float))
    d = np.abs(wrap(vel[None, :] - vc[:, None], va(lam, Ts)))
    k = int(round(notch * M))
    mask = np.zeros(d.shape, bool)
    np.put_along_axis(mask, np.argsort(d, axis=1, kind="stable")[:, :k], True, axis=1)
    return mask if np.ndim(v_center) else mask[0]


def sz_process(V, psi, strong=1, weak=2, notch=0.75, win="hann", N=1.0, Ts=TS, lam=LAM):
    """Phase-coding (SZ-style) recovery of two overlaid trips, along the last axis of V:
      1. cohere to the strong trip; its pulse-pair velocity sets the notch center
      2. window and DFT; zero the round(notch·M) bins around the strong-trip velocity
      3. inverse DFT and cohere to the weak trip; pulse-pair velocity of the weak trip
    Which trip is strong comes from somewhere else (on the WSR-88D, the long-PRT surveillance
    scan of the split cut). This is the core of SZ-2 without its censoring rules, clutter
    handling or the use of the surveillance width.
    Returns a dict: v_strong, S_strong, v_weak, vel (ascending), P (strong-cohered periodogram),
    Pn (after the notch), Py (weak-cohered periodogram), mask (notched bins), y (weak-cohered
    samples, still windowed)."""
    V = np.asarray(V)
    M = V.shape[-1]
    xs = cohere(V, psi, strong)
    ms = moments(xs, N, Ts, lam)
    vel, P = periodogram(xs, Ts, lam, win)
    mask = sz_notch_mask(ms["v"], M, notch, Ts, lam).reshape(P.shape)
    _, order = vel_axis(M, Ts, lam)
    mask_f = np.empty_like(mask)
    mask_f[..., order] = mask                                   # back to np.fft order
    X = np.fft.fft(xs * window(win, M), axis=-1)
    X[mask_f] = 0
    y = np.fft.ifft(X, axis=-1) * np.exp(1j * (trip_phase(psi, strong, M) - trip_phase(psi, weak, M)))
    vw = -lam / (4 * np.pi * Ts) * np.angle(autocorr(y, 1))
    Py = (np.abs(np.fft.fft(y, axis=-1)) ** 2 / M ** 2)[..., order]
    return dict(v_strong=ms["v"], S_strong=ms["S"], v_weak=vw, vel=vel, P=P, Pn=np.where(mask, 0.0, P),
                Py=Py, mask=mask, y=y)


def sz_recover(V, phase_strong, phase_weak, notch=0.75, win="hann", Ts=TS, lam=LAM):
    """The velocities of two overlaid, phase-coded trips, for samples V [..., M] and the phase each trip
    carries in them (phase_strong, phase_weak: [M] or [..., M], in radians). The steps are those of
    sz_process, which takes the transmitted code instead; this form suits recorded data whose first
    trip is already coherent (its phase is then 0). Returns (v_strong, v_weak)."""
    V = np.asarray(V)
    M = V.shape[-1]
    ps, pw = np.broadcast_to(phase_strong, V.shape), np.broadcast_to(phase_weak, V.shape)
    xs = V * np.exp(-1j * ps)
    vs = -lam / (4 * np.pi * Ts) * np.angle(autocorr(xs, 1))
    mask = sz_notch_mask(np.ravel(vs), M, notch, Ts, lam).reshape(V.shape)
    _, order = vel_axis(M, Ts, lam)
    mask_f = np.empty_like(mask)
    mask_f[..., order] = mask
    X = np.fft.fft(xs * window(win, M), axis=-1)
    X[mask_f] = 0
    y = np.fft.ifft(X, axis=-1) * np.exp(1j * (ps - pw))
    return vs, -lam / (4 * np.pi * Ts) * np.angle(autocorr(y, 1))


KAPPAS = {"2/3": (2, 3), "3/4": (3, 4), "4/5": (4, 5)}      # PRT ratio T1/T2 = m/n


def sprt_times(M, T1, kappa=(2, 3)):
    """Pulse times of a staggered PRT dwell (T1, T2, T1, … between pulses) and T2 = T1·n/m."""
    m, n = kappa
    steps = np.where(np.arange(M - 1) % 2 == 0, m, n)
    return np.r_[0, np.cumsum(steps)] * (T1 / m), T1 * n / m


def simulate_sprt(M, S=1.0, v=0.0, sv=2.0, N=0.0, T1=TS, kappa=(2, 3), lam=LAM, n=1, rng=None):
    """Staggered PRT samples (T1 between pulses 0 and 1, T2 between 1 and 2, …) of a Gaussian-
    spectrum echo plus white noise. The echo is simulated on the uniform grid u = T1/m
    (T1 = m·u, T2 = n·u) with simulate() and picked at the pulse times. Returns [n, M]."""
    rng = _rng(rng)
    m_, n_ = kappa
    idx = np.r_[0, np.cumsum(np.where(np.arange(M - 1) % 2 == 0, m_, n_))]
    x = simulate(int(idx[-1]) + 1, S, v, sv, 0.0, T1 / m_, lam, n, rng)[:, idx]
    return x + (np.sqrt(N) * crandn((n, M), rng) if N > 0 else 0)


def sprt_velocities(V, T1, T2, lam=LAM):
    """v1 and v2 of a staggered PRT dwell whose first interval is T1: v1 from the pairs T1 apart
    (pulses 0–1, 2–3, …), v2 from the pairs T2 apart (1–2, 3–4, …). Each aliases in its own
    interval, ±λ/(4T1) and ±λ/(4T2). Returns (v1, v2, R1, R2)."""
    V = np.asarray(V)
    R1 = np.mean(np.conj(V[..., 0:-1:2]) * V[..., 1::2], -1)
    R2 = np.mean(np.conj(V[..., 1:-1:2]) * V[..., 2::2], -1)
    return (-lam / (4 * np.pi * T1) * np.angle(R1), -lam / (4 * np.pi * T2) * np.angle(R2), R1, R2)


_RULES = {}


def sprt_rules(T1, T2, lam=LAM):
    """The velocity-difference transfer function of staggered PRT. Without estimation errors,
    v1 − v2 takes a few discrete values over the extended interval ±ve = λ/(4(T2 − T1)), and each
    value tells how many times v1 has aliased (v = v1 + 2·k1·va1). Returns (levels, k1, ve) with
    the levels in increasing order; the decision boundaries are halfway between levels."""
    key = (round(T1 * 1e9), round(T2 * 1e9), round(lam * 1e6))
    if key not in _RULES:
        va1, va2, ve = lam / (4 * T1), lam / (4 * T2), lam / (4 * (T2 - T1))
        v = np.linspace(-ve, ve, 200001)[1:-1]
        v1, v2 = wrap(v, va1), wrap(v, va2)
        d = np.round(v1 - v2, 6)
        k1 = np.round((v - v1) / (2 * va1)).astype(int)
        lev, idx = np.unique(d, return_index=True)
        for L, k in zip(lev, k1[idx]):
            if np.any(k1[d == L] != k):
                raise ValueError("ambiguous rule table: T1/T2 must be a ratio of small coprime integers")
        _RULES[key] = (lev, k1[idx], ve)
    return _RULES[key]


def dealias_sprt(v1, v2, T1, T2, lam=LAM):
    """Staggered PRT dealiasing with the rule table: the measured v1 − v2 picks the nearest level
    of sprt_rules, and v1 is corrected by that level's 2·k1·va1. Returns v in ±ve."""
    lev, k1, ve = sprt_rules(T1, T2, lam)
    d = np.asarray(v1) - np.asarray(v2)
    i = np.argmin(np.abs(d[..., None] - lev), axis=-1)
    return wrap(np.asarray(v1) + 2 * k1[i] * lam / (4 * T1), ve)


def dealias_pair(va, vb, va_a, va_b, vmax):
    """Dealiasing with two unambiguous velocities in any ratio (two scans, say): of all the candidates
    va + 2k·va_a and vb + 2l·va_b with |va + 2k·va_a| <= vmax, take the pair that agrees best.
    Returns (v, gap): the candidate from va and the disagreement of its pair (m/s)."""
    va, vb = np.asarray(va, float), np.asarray(vb, float)
    v, gap = np.full(va.shape, np.nan), np.full(va.shape, np.inf)
    for k in range(-int((vmax / va_a + 1) // 2), int((vmax / va_a + 1) // 2) + 1):
        c = va + 2 * k * va_a
        d = np.abs(wrap(c - vb, va_b))                     # distance to the nearest candidate from vb
        better = (np.abs(c) <= vmax) & (d < gap)
        v, gap = np.where(better, c, v), np.where(better, d, gap)
    return v, np.where(np.isfinite(v), gap, np.nan)


def sprt_segments(r_km, T1, T2):
    """Segment of each range for staggered PRT with no echoes beyond ra2 = cT2/2:
    1 = I (r < ra2 − ra1), 2 = II (up to ra1), 3 = III (ra1 to ra2), 0 = beyond ra2."""
    r = np.asarray(r_km) * 1e3
    a1, a2 = ra(T1), ra(T2)
    return np.where(r < a2 - a1, 1, np.where(r < a1, 2, np.where(r < a2, 3, 0)))


def sprt_process(X, prt_s, r_km, N, lam=LAM, thr_db=3.5, t_over_db=5.0):
    """Staggered PRT processing of one radial (after Torres et al. 2004), with range unfolding.

    X: [M, G] complex samples, row n holding the receive window after pulse n (gates beyond that
    window's length are ignored); prt_s: [M] the interval after each pulse (two values, T1 and T2,
    alternating); r_km: [G] gate centers, with ra1 = cT1/2 a whole number of gates; N: noise.
    Echoes are assumed to lie within ra2 = cT2/2. Windows that follow a T1 interval hold, at
    range r, the second-trip echo from r + ra1 as well.
      segment I   (r < ra2 − ra1): power from the windows after T2 intervals (clean); every
                  velocity pair has one sample overlaid with segment III
      segment II  power and velocity from clean samples
      segment III (r ≥ ra1): power from the long windows; the samples of each pair come from
                  the long window at r and from the second trip seen at r − ra1 (overlaid)
    An overlaid pair of gates (r in I, r + ra1 in III) keeps the stronger echo if it exceeds
    the weaker by t_over_db and censors the weaker; within t_over_db both are censored.
    Returns a dict of per-gate arrays: S, snr_db, v1, v2, v (dealiased), seg, censored (overlay),
    weak (SNR below thr_db), T1, T2."""
    X = np.asarray(X)
    prt = np.asarray(prt_s, float)
    r = np.asarray(r_km, float)
    M, G = X.shape
    T1, T2 = float(prt.min()), float(prt.max())
    dr = r[1] - r[0]
    sh = int(round(ra(T1) / 1e3 / dr))
    seg = sprt_segments(r, T1, T2)
    short = np.where(np.isclose(prt, T1))[0]
    long_ = np.where(np.isclose(prt, T2))[0]
    s_pairs = short[short + 1 < M]                       # n short, n+1 long: lag T1
    l_pairs = long_[long_ + 1 < M]                       # n long, n+1 short: lag T2
    R1 = np.zeros(G, complex); R2 = np.zeros(G, complex); P = np.zeros(G)
    a = np.arange(G) < sh                                # inside the short window
    R1[a] = np.mean(np.conj(X[s_pairs][:, a]) * X[s_pairs + 1][:, a], 0)
    R2[a] = np.mean(np.conj(X[l_pairs][:, a]) * X[l_pairs + 1][:, a], 0)
    P[a] = np.mean(np.abs(X[short][:, a]) ** 2, 0)                     # clean in I and II
    II = a & (seg == 2)
    P[II] = np.mean(np.abs(X[:, II]) ** 2, 0)                          # all windows in II
    g3 = np.where(seg == 3)[0]
    if g3.size:
        p = long_[(long_ >= 1) & (long_ + 2 < M)]         # long windows (each follows a T1 interval)
        R1[g3] = np.mean(np.conj(X[p][:, g3 - sh]) * X[p][:, g3], 0)
        R2[g3] = np.mean(np.conj(X[p][:, g3]) * X[p + 2][:, g3 - sh], 0)
        P[g3] = np.mean(np.abs(X[long_][:, g3]) ** 2, 0)
    S = P - N
    with np.errstate(divide="ignore", invalid="ignore"):
        snr = 10 * np.log10(np.where(S > 0, S / N, np.nan))
    v1 = -lam / (4 * np.pi * T1) * np.angle(R1)
    v2 = -lam / (4 * np.pi * T2) * np.angle(R2)
    v = dealias_sprt(v1, v2, T1, T2, lam)
    weak = ~(snr > thr_db) | (seg == 0)
    cens = np.zeros(G, bool)
    for g in g3:
        gi = g - sh
        if not weak[g] and not weak[gi]:
            d = snr[g] - snr[gi]
            if d >= t_over_db:
                cens[gi] = True
            elif d <= -t_over_db:
                cens[g] = True
            else:
                cens[g] = cens[gi] = True
    return dict(S=S, snr_db=snr, v1=v1, v2=v2, v=v, seg=seg, censored=cens, weak=weak, T1=T1, T2=T2)


# ----------------------------------------------------------------------------
# Data quality: censoring (NB7)
# ----------------------------------------------------------------------------
def _log_factorials(M):
    return np.concatenate(([0.0], np.cumsum(np.log(np.arange(1, M)))))       # log k!, k = 0 … M−1


def erlang_sf(x, M):
    """P(E_1 + … + E_M > x) for independent unit-mean exponentials E_k: the survival
    function of an Erlang (Gamma(M, 1)) variable, exp(−x) Σ_{k=0}^{M−1} x^k/k!.
    For noise alone, M·R̂(0)/N is such a sum (white noise, M independent power samples,
    Doviak and Zrnić Section 4.3), so a threshold of g on R̂(0)/N has a false-alarm
    probability erlang_sf(g·M, M). Computed in log space; x may be an array."""
    x_in = np.asarray(x, float)
    x = x_in.reshape(-1)
    k = np.arange(M)
    out = np.ones(x.shape)
    pos = x > 0
    if pos.any():
        t = k * np.log(x[pos, None]) - _log_factorials(M) - x[pos, None]
        mx = t.max(-1, keepdims=True)
        out[pos] = np.exp(mx[:, 0] + np.log(np.sum(np.exp(t - mx), -1)))
    out = np.clip(out, 0.0, 1.0)
    return out.reshape(x_in.shape) if x_in.ndim else float(out[0])


def erlang_isf(p, M, tol=1e-12):
    """Inverse of erlang_sf: the x with P(E_1 + … + E_M > x) = p (bisection on log x).
    The power threshold on R̂(0)/N for a false-alarm probability p is erlang_isf(p, M)/M."""
    lo, hi = np.log(1e-12), np.log(M + 60 * np.sqrt(M) + 100)
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if erlang_sf(np.exp(mid), M) > p:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    return float(np.exp(0.5 * (lo + hi)))


def lag_sum(V, N, axis=-1):
    """Coherency-based detection statistic (R̂(0) + 2|R̂(1)| + 2|R̂(2)|)/N: the power plus the
    magnitudes of the first two lags on each side. White noise adds only to R̂(0), so the lags
    add evidence when the echo is correlated from pulse to pulse."""
    return (autocorr(V, 0, axis) + 2 * np.abs(autocorr(V, 1, axis)) + 2 * np.abs(autocorr(V, 2, axis))) / N


def sqi(V, axis=-1):
    """Signal quality index |R̂(1)|/R̂(0): about √(π/(4(M−1))) for white noise and up to |ρ(Ts)|
    for a strong echo. It needs no noise power, so its false-alarm rate does not move when the
    noise level does."""
    return np.abs(autocorr(V, 1, axis)) / np.maximum(autocorr(V, 0, axis), 1e-30)


def censor_snr(R0, N_hat, thr_db=2.0):
    """SNR censoring as weather radars apply it: keep a gate if its estimated SNR,
    (R̂(0) − N̂)/N̂, exceeds thr_db. Returns a boolean mask."""
    return (np.asarray(R0) - N_hat) > N_hat * 10 ** (thr_db / 10)


# ----------------------------------------------------------------------------
# Data quality: range oversampling (NB7)
# ----------------------------------------------------------------------------
def ovs_correlation(L, pulse_scale=1.0, os=600):
    """Range correlation of the L samples of one gate taken τ/L apart (range oversampling)
    for the idealized system NB7 uses: a rectangular transmitted pulse of length τ and a
    receiver filter matched to it (rectangular impulse response of length τ).
    Returns (Cs, Cn), the L×L correlation matrices of
      Cs  the weather signal, for uniform reflectivity: the range weighting function W is
          the pulse convolved with the filter (a triangle of base 2τ), and samples d apart
          correlate as ∫W(t)W(t+d)dt / ∫W²
      Cn  the noise: the filter's own autocorrelation, 1 − |d|/τ
    pulse_scale makes the true pulse that much longer (W becomes a trapezoid) while the
    filter stays the same: the 'mismeasured range correlation' of NB7 widget 2."""
    pl = max(int(round(pulse_scale * os)), 1)
    W = np.convolve(np.ones(pl), np.ones(os)) / os
    Wp = np.concatenate((W, np.zeros(os * L)))
    e = np.sum(W ** 2)
    sh = [int(round(d * os / L)) for d in range(L)]
    rs = np.array([np.sum(Wp[:W.size] * Wp[s:s + W.size]) / e for s in sh])
    rn = np.array([max(1 - d / L, 0.0) for d in range(L)])
    idx = np.abs(np.arange(L)[:, None] - np.arange(L)[None, :])
    return rs[idx], rn[idx]


def whitening(Cs):
    """Symmetric whitening (decorrelation) matrix T = Cs^(−1/2) from the eigendecomposition
    Cs = U Λ Uᵀ:  T = U Λ^(−1/2) Uᵀ, so that T Cs Tᵀ = I. Applied to the L oversampled samples
    of a gate it turns them into L uncorrelated weather samples (Torres and Zrnić 2003)."""
    w, U = np.linalg.eigh(np.asarray(Cs, float))
    return U @ np.diag(1 / np.sqrt(np.maximum(w, 1e-15))) @ U.T


def noise_enhancement(T, Cn):
    """Noise enhancement factor of a range transformation T: the mean noise power at its
    output relative to its input, tr(T Cn Tᵀ)/L."""
    T = np.asarray(T)
    return float(np.trace(T @ Cn @ T.T) / T.shape[0])


def _ovs_T(mode, Cs):
    L = Cs.shape[0]
    return {"avg": np.eye(L), "white": whitening(Cs)}[mode]


def ovs_power_sd(L, M, snr_db=None, sv=2.0, Ts=TS, lam=LAM, mode="white", pulse_scale=1.0):
    """Relative SD of the noise-subtracted power estimate of one gate (exact, Gaussian signal):
      'conv'   conventional sampling: one sample per gate, M pulses
      'avg'    L oversampled samples per gate, averaged as they are
      'white'  L oversampled samples, whitened with T = Cs^(−1/2), then averaged
    The estimate is Ŝ = (1/(LM)) Σ|x|² − N·tr(T Cn Tᵀ)/L with x = T·(samples). For a complex
    Gaussian vector with covariance Σ, var((1/n)Σ|x_i|²) = (1/n²) Σ_ij |Σ_ij|²; here Σ is a
    Kronecker product of the range covariance after T and the time correlation |ρ(mTs)|.
    snr_db=None: signal only. pulse_scale: the true pulse relative to the one the whitening
    was designed for (ovs_correlation); the SD is relative to the true S. Returns a float."""
    S = 1.0
    N = 0.0 if snr_db is None else 10 ** (-snr_db / 10)
    m = np.arange(M)
    Ct = rho_gauss(np.abs(m[:, None] - m[None, :]), sv, Ts, lam)
    if mode == "conv":
        A, B = np.ones((1, 1)), np.ones((1, 1))
    else:
        Cs0, Cn = ovs_correlation(L)
        Cs = Cs0 if pulse_scale == 1.0 else ovs_correlation(L, pulse_scale)[0]
        T = _ovs_T(mode, Cs0)
        A, B = T @ Cs @ T.T, T @ Cn @ T.T
    n = A.shape[0] * M
    tot = (S ** 2 * np.sum(A ** 2) * np.sum(Ct ** 2) + 2 * S * N * np.sum(A * B) * M
           + N ** 2 * np.sum(B ** 2) * M)
    return float(np.sqrt(tot) / n / S)


def ovs_vrf(L, M, snr_db=None, sv=2.0, Ts=TS, lam=LAM, mode="white"):
    """Variance reduction factor of oversampled processing against conventional sampling:
    var(conv)/var(mode) of the power estimate, from ovs_power_sd."""
    return (ovs_power_sd(L, M, snr_db, sv, Ts, lam, "conv") / ovs_power_sd(L, M, snr_db, sv, Ts, lam, mode)) ** 2


def ovs_bias_db(L, pulse_scale, mode="white"):
    """Bias (dB) of the power estimate when the true pulse is pulse_scale times the one the
    transformation was designed for: the signal gain tr(T Cs_true Tᵀ)/L, relative to the gain
    of the correctly designed transformation (so averaging is compared fairly)."""
    Cs0, _ = ovs_correlation(L)
    Cs1, _ = ovs_correlation(L, pulse_scale)
    T = _ovs_T(mode, Cs0)
    return float(10 * np.log10(np.trace(T @ Cs1 @ T.T) / np.trace(T @ Cs0 @ T.T)))


def _sqrtm_sym(C):
    w, U = np.linalg.eigh(np.asarray(C, float))
    return U @ np.diag(np.sqrt(np.maximum(w, 0))) @ U.T


def simulate_ovs(L, M, S=1.0, v=0.0, sv=2.0, N=1.0, Ts=TS, lam=LAM, n=1, rng=None, pulse_scale=1.0):
    """Oversampled time series of n independent gates: array [n, L, M]. The weather signal has
    the range correlation of ovs_correlation (one gate, uniform reflectivity) and the time
    correlation of simulate(); noise is white in time and correlated in range by the filter."""
    rng = _rng(rng)
    Cs, Cn = ovs_correlation(L, pulse_scale)
    Z = simulate(M, 1.0, v, sv, 0.0, Ts, lam, n * L, rng).reshape(n, L, M)
    X = np.sqrt(S) * np.einsum("ij,njm->nim", _sqrtm_sym(Cs), Z)
    if N > 0:
        X = X + np.sqrt(N) * np.einsum("ij,njm->nim", _sqrtm_sym(Cn), crandn((n, L, M), rng))
    return X


def ovs_power(X, N, mode="white"):
    """Noise-subtracted power per gate from oversampled samples X [..., L, M]:
    'conv' uses the first sample of each gate only, 'avg' all L as they are, 'white' all L
    after whitening. Returns Ŝ with the same leading shape."""
    X = np.asarray(X)
    L = X.shape[-2]
    if mode == "conv":
        return np.mean(np.abs(X[..., 0, :]) ** 2, -1) - N
    Cs, Cn = ovs_correlation(L)
    T = _ovs_T(mode, Cs)
    Y = np.einsum("ij,...jm->...im", T, X)
    return np.mean(np.abs(Y) ** 2, (-2, -1)) - N * noise_enhancement(T, Cn)


# ----------------------------------------------------------------------------
# Scan design (NB7)
# ----------------------------------------------------------------------------
def range_to_height(h_km, elev_deg, ke=4 / 3, a_km=6371.0):
    """Slant range (km) at which the beam center reaches height h_km: beam_height solved for r."""
    Re = ke * a_km
    s = np.sin(np.radians(elev_deg))
    return -Re * s + np.sqrt((Re * s) ** 2 + (np.asarray(h_km) + Re) ** 2 - Re ** 2)


def tilt_time(Ts, M, step_deg=1.0, faces=1):
    """Time (s) for one 360° scan at one elevation: 360/step_deg dwells of M·Ts each, shared
    among `faces` simultaneous beams (1 for a rotating dish, 4 for a four-faced array)."""
    return 360.0 / step_deg * M * Ts / faces


def parse_tilts(text):
    """Scan description, one tilt per line: 'elev Ts_ms M' for one scan with a single PRT, or
    'elev Ts_ms M Ts2_ms M2' for a split cut (long-PRT surveillance scan, then short-PRT Doppler
    scan). Text after '#' is ignored. Returns [(elev_deg, [(Ts_s, M), ...]), ...]."""
    out = []
    for n, line in enumerate(text.splitlines(), 1):
        f = line.split("#")[0].replace(",", " ").split()
        if not f:
            continue
        if len(f) not in (3, 5):
            raise ValueError(f"line {n}: expected 'elev Ts_ms M' or 'elev Ts_ms M Ts2_ms M2', got {line.strip()!r}")
        try:
            x = [float(v) for v in f]
        except ValueError:
            raise ValueError(f"line {n}: numbers only, got {line.strip()!r}") from None
        scans = [(x[1] * 1e-3, int(round(x[2])))] + ([(x[3] * 1e-3, int(round(x[4])))] if len(x) == 5 else [])
        if any(Ts <= 0 or M < 2 for Ts, M in scans):
            raise ValueError(f"line {n}: Ts must be positive and M at least 2")
        out.append((x[0], scans))
    if not out:
        raise ValueError("no tilts")
    if len(out) > 8:
        raise ValueError("at most eight tilts")
    return out


def scan_check(tilts, lam=LAM, step_deg=1.0, faces=1, ovs_L=0, ref_snr=8.0, ref_sv=4.0, top_km=18.0,
               cover_km=460.0, v_sd=None, z_range_avg=Z_RANGE_AVG):
    """The NB7 check table, one row per tilt of tilts = [(elev_deg, [(Ts, M), ...]), ...]
    (one scan, or a split cut with the surveillance scan first). For each tilt:
      need_km   range the tilt has to cover: to the storm top (beam center at top_km) or to
                cover_km, whichever is nearer
      ra_km     unambiguous range of the first (surveillance) scan
      va        unambiguous velocity of the last (Doppler) scan
      z_sd      SD of Z (dB, σZ = 10 log(1 + SD/S)) from the first scan: signal only, averaged
                over z_range_avg range samples (Doviak and Zrnić Table 6.1)
      v_sd      SD of the pulse-pair velocity (m/s) from the last scan at ref_snr and ref_sv;
                v_sd(M, snr_db, sv, Ts, lam) supplies it (for instance from a precomputed table),
                otherwise moment_sd_theory (first order)
      time_s    time for the tilt's scans; rate (deg/s) per scan
    A rotating dish (faces = 1) adds the rotation width (rotation_width) to ref_sv; an array
    (faces > 1) does not, and shares the dwells among its faces. ovs_L > 0 applies range
    oversampling with whitening: the variances are divided by ovs_vrf at that L (Z signal only,
    v at ref_snr), but never below conventional processing (adaptive processing switches back).
    Returns a list of dicts."""
    rows = []
    for elev, scans in tilts:
        need = float(min(cover_km, range_to_height(top_km, elev)))
        rates = [step_deg / (M * Ts) for Ts, M in scans]

        def sv_eff(Ts, M):
            return ref_sv if faces > 1 else float(np.hypot(ref_sv, rotation_width(step_deg / (M * Ts), BEAM_DEG, lam)))
        Ts, M = scans[0]
        sv = sv_eff(Ts, M)
        vrf = max(ovs_vrf(ovs_L, M, None, sv, Ts, lam), 1.0) if ovs_L else 1.0
        z_sd = float(sd_db(moment_sd_theory(M, 1.0, sv, 0.0, Ts, lam)["S"] / np.sqrt(z_range_avg * vrf)))
        Ts, M = scans[-1]
        sv = sv_eff(Ts, M)
        vs = (v_sd(M, ref_snr, sv, Ts, lam) if v_sd is not None
              else moment_sd_theory(M, 10 ** (ref_snr / 10), sv, 1.0, Ts, lam)["v"])
        vrf = max(ovs_vrf(ovs_L, M, ref_snr, sv, Ts, lam), 1.0) if ovs_L else 1.0
        times = [tilt_time(T_, M_, step_deg, faces) for T_, M_ in scans]
        rows.append(dict(elev=elev, scans=scans, need_km=need, ra_km=ra(scans[0][0]) / 1e3,
                         va=va(lam, scans[-1][0]), z_sd=z_sd, v_sd=float(vs / np.sqrt(vrf)),
                         time_s=float(sum(times)), times=times, rates=rates, sv_eff=sv))
    return rows


# ----------------------------------------------------------------------------
# Precomputed tables
# ----------------------------------------------------------------------------
def interp_grid(values, axes, point):
    """Multilinear interpolation in a table. values: array with one dimension per
    axis (extra trailing dimensions are carried along); axes: list of increasing
    1-D grids; point: one coordinate per axis (clipped to the grid)."""
    out = np.asarray(values, float)
    for ax, x in zip(axes, point):
        ax = np.asarray(ax, float)
        x = float(np.clip(x, ax[0], ax[-1]))
        i = int(np.clip(np.searchsorted(ax, x) - 1, 0, ax.size - 2))
        t = (x - ax[i]) / (ax[i + 1] - ax[i])
        out = (1 - t) * out[i] + t * out[i + 1]
    return out


def threshold_for_pfa(x, sf, pfa):
    """Threshold on the grid x at which a survival function sf (P(statistic > x), decreasing)
    falls to pfa, interpolated in log10(sf). Used with NB7's noise-only tables."""
    s = np.asarray(sf, float)
    ok = s > 0
    lx, ls = np.asarray(x, float)[ok], -np.log10(s[ok])
    ls = np.maximum.accumulate(ls)                     # guard against Monte Carlo wiggles
    return float(np.interp(-np.log10(pfa), ls, lx))


def snr_at_pd(snr, pd, target=0.5):
    """SNR at which a detection curve pd(snr) (increasing) first reaches target (linear
    interpolation); NaN if it never does."""
    pd = np.asarray(pd, float)
    if pd.max() < target:
        return float("nan")
    i = int(np.argmax(pd >= target))
    if i == 0:
        return float(snr[0])
    return float(snr[i - 1] + (snr[i] - snr[i - 1]) * (target - pd[i - 1]) / (pd[i] - pd[i - 1]))


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
class Sector:
    """A sector of time series in the course format (see load_sector)."""

    def __init__(self, d):
        s = np.asarray(d["scale"], dtype=np.float32)
        if s.ndim:                      # one factor per radial and gate (large dynamic range)
            s = s[..., None]
        self.vh = (d["ih"].astype(np.float32) + 1j * d["qh"].astype(np.float32)) * s
        self.vv = (d["iv"].astype(np.float32) + 1j * d["qv"].astype(np.float32)) * s if "iv" in d else None
        self.range_km = d["range_km"].astype(float)
        self.az_deg = d["az_deg"].astype(float)
        self.lam = float(d["lam_m"])
        self.Ts = float(d["prt_s"])
        self.noise_h = float(d["noise_h"])
        self.noise_v = float(d["noise_v"]) if "noise_v" in d else None
        self.zcal_db = float(d["zcal_db"])
        self.label = str(d["label"])
        self.presets = {str(k): float(v) for k, v in zip(d["presets_name"], d["presets_km"])}
        names = [str(k) for k in d["presets_name"]]
        self.preset_rad = {k: int(v) for k, v in zip(names, d["presets_rad"])} if "presets_rad" in d else {}
        self.preset_npool = {k: int(v) for k, v in zip(names, d["presets_npool"])} if "presets_npool" in d else {}
        self.ref = {k[4:]: d[k] for k in d.files if k.startswith("ref_")}
        self.tilt_power = d["tilt_power"] if "tilt_power" in d else None
        self.n_rad, self.n_gates, self.M = self.vh.shape
        self.center = self.n_rad // 2

    def gate(self, name_or_km, offset=0):
        km = self.presets[name_or_km] if isinstance(name_or_km, str) else float(name_or_km)
        return int(np.clip(np.argmin(np.abs(self.range_km - km)) + offset, 0, self.n_gates - 1))

    def radial(self, name):
        """Radial index of a named gate (the center radial unless the file gives one)."""
        return self.preset_rad.get(name, self.center)

    def radials(self, name, pool=True):
        """Radials that go with a named gate: its own radial, or the group to pool
        (every radial unless the file says how many)."""
        c = self.radial(name)
        if not pool:
            return np.array([c])
        n = self.preset_npool.get(name, self.n_rad)
        if n >= self.n_rad:
            return np.arange(self.n_rad)
        lo = int(np.clip(c - n // 2, 0, self.n_rad - n))
        return np.arange(lo, lo + n)

    def __repr__(self):
        return (f"{self.label}: {self.n_rad} radials × {self.n_gates} gates × {self.M} pulses, "
                f"λ = {self.lam*100:.1f} cm, PRT = {self.Ts*1e3:g} ms, "
                f"{'H and V' if self.vv is not None else 'H only'}")


def load_sector(path="data/sector.npz"):
    """Load a sector saved in the course format:
      ih, qh [, iv, qv]  int16 [n_rad, n_gates, M]   I and Q in counts
      scale              float, or [n_rad, n_gates]   multiply counts by this
      noise_h [, noise_v] noise power per sample, in (scaled) units of |V|^2
      range_km [n_gates], az_deg [n_rad], lam_m, prt_s
      zcal_db            dBZ = 10log10(S/N) + 20log10(r_km/50) + zcal_db
      label, presets_name [k], presets_km [k]
      presets_rad [k], presets_npool [k]   optional: radial of each named gate and the
                         number of radials around it to pool (1 = that radial only)
      ref_*              optional reference profiles per gate (NaN where undefined)
      tilt_power         optional [n_az, n_gates] mean power for the whole tilt
    """
    with np.load(path, allow_pickle=False) as d:
        return Sector(d)


# ----------------------------------------------------------------------------
# Interactive panels
# ----------------------------------------------------------------------------
def live_panel(func, advanced=None, note=None, sync=None, **controls):
    """Interactive figure that does not rely on output capture.

    func(**values) must return (fig, text). The figure is rendered to a PNG and
    shown in an Image widget, and the text in a box under it, so nothing a panel
    draws or prints can end up under another cell, even if the kernel routes
    widget output to the wrong place. Sliders update when released. An error in
    func is shown in the panel's own text box instead of the notebook.

    advanced: optional dict of further controls (name -> widget), shown in a
    collapsed "Advanced controls" group under the main ones; their values are
    passed to func like the others.
    note: optional line of HTML shown above the controls (a predict-first prompt,
    or one sentence on what to watch).
    sync: optional function sync(changed, controls), called before the panel redraws,
    with the widget that changed and the dict of all controls by name. It may set the
    value of other controls (a preset that fills in a text box, say); those changes do
    not trigger redraws of their own, so the panel is drawn once per user action.
    """
    import html
    import io
    import traceback
    import ipywidgets as W
    import matplotlib.pyplot as plt
    from IPython.display import display

    advanced = dict(advanced or {})
    clash = set(advanced) & set(controls)
    if clash:
        raise ValueError(f"controls named twice: {sorted(clash)}")
    every = {**controls, **advanced}
    for c in every.values():
        if hasattr(c, "continuous_update"):
            c.continuous_update = False
        c.style = {"description_width": "110px"}
        c.layout = W.Layout(width="330px")
    img = W.Image(format="png", layout=W.Layout(max_width="100%", height="auto"))
    status = W.HTML()
    txt = W.HTML()

    def update(_=None):
        status.value = "<i style='color:gray'>updating…</i>"
        try:
            fig, text = func(**{k: c.value for k, c in every.items()})
            buf = io.BytesIO()
            fig.savefig(buf, format="png", dpi=plt.rcParams["figure.dpi"], bbox_inches="tight")
            plt.close(fig)
            img.value = buf.getvalue()
            txt.value = "<pre style='font-size:12px;margin:0'>" + html.escape(text) + "</pre>"
        except Exception:
            plt.close("all")
            txt.value = ("<pre style='font-size:12px;margin:0;color:#b00'>"
                         + html.escape(traceback.format_exc(limit=3)) + "</pre>")
        status.value = ""

    busy = [False]

    def changed(change):
        if busy[0]:                                        # a value set by sync: no redraw of its own
            return
        if sync is not None:
            busy[0] = True
            try:
                sync(change["owner"], every)
            finally:
                busy[0] = False
        update()

    for c in every.values():
        c.observe(changed, names="value")

    def columns(ctl):
        return W.HBox([W.VBox(ctl[i::2]) for i in range(2)] if len(ctl) > 2 else [W.VBox(ctl)])

    rows = [W.HTML("<div style='margin:4px 0 6px 0'>" + note + "</div>")] if note else []
    rows.append(columns(list(controls.values())))
    if advanced:
        try:
            acc = W.Accordion(children=[columns(list(advanced.values()))], titles=("Advanced controls",))
        except TypeError:                                  # ipywidgets 7
            acc = W.Accordion(children=[columns(list(advanced.values()))])
            acc.set_title(0, "Advanced controls")
        acc.selected_index = None                          # starts collapsed
        rows.append(acc)
    update()
    display(W.VBox(rows + [status, img, txt]))


# ----------------------------------------------------------------------------
# Radar images (Level II), for the openings
# ----------------------------------------------------------------------------
VIEW_STEP = {"REF": 0.5, "VEL": 0.5, "SW": 0.5, "ZDR": 0.1, "RHO": 0.01, "CFP": 1.0}


class View:
    """One sweep of a radar, clipped around a storm, on a map in km from a chosen origin.
    az (deg, gate centers), r (km), x0, y0 (where the radar is), elev (deg), t (s of the day),
    label, and f: the fields ("REF", "VEL", "SW", "ZDR", "RHO", "CFP") as [azimuth, range], NaN = no data."""

    def __init__(self, az, geo, label, fields):
        n = next(iter(fields.values())).shape[1]
        self.az, self.label, self.f = np.asarray(az, float), label, fields
        self.r = geo[0] + geo[1] * np.arange(n)
        self.dr, self.x0, self.y0, self.rot, self.elev, self.t = (float(g) for g in geo[1:7])

    def xy(self, az, r):
        """Map coordinates (km) of points at azimuth az (deg) and range r (km) from this radar."""
        a = np.radians(np.asarray(az) + self.rot)
        return self.x0 + r * np.sin(a), self.y0 + r * np.cos(a)

    def polar(self, x, y):
        """Azimuth (deg) and range (km) from this radar to a point on the map."""
        return (np.degrees(np.arctan2(x - self.x0, y - self.y0)) - self.rot) % 360, float(np.hypot(x - self.x0, y - self.y0))

    def centers(self):
        return self.xy(self.az[:, None], self.r[None, :])

    def edges(self):
        a = self.az
        full = a.size > 1 and (a[0] + 360 - a[-1]) < 3 * np.median(np.diff(a))
        ext = np.r_[a[-1] - 360, a, a[0] + 360] if full else np.r_[2 * a[0] - a[1], a, 2 * a[-1] - a[-2]]
        return self.xy((0.5 * (ext[1:] + ext[:-1]))[:, None], np.r_[self.r - self.dr / 2, self.r[-1] + self.dr / 2][None, :])


def load_views(path):
    """The sweeps in an opening-image file, as a dict of View."""
    with np.load(path, allow_pickle=False) as d:
        out = {}
        for k in d.files:
            if not k.endswith("_geo"):
                continue
            n = k[:-4]
            f = {}
            for key, step in VIEW_STEP.items():
                if n + "_" + key in d.files:
                    q = d[n + "_" + key]
                    f[key] = np.where(q == -128, np.nan, q * step)
            out[n] = View(d[n + "_az"], d[k], str(d[n + "_label"]), f)
    return out


def ppi(ax, view, data, vmin, vmax, cmap="turbo", box=None, where=None):
    """Draws a field of a View as a map. data: a field name or an array; where: gates to show.
    Returns the mesh, for a color bar."""
    d = view.f[data] if isinstance(data, str) else np.asarray(data, float)
    if where is not None:
        d = np.where(where, d, np.nan)
    x, y = view.edges()
    h = ax.pcolormesh(x, y, np.ma.masked_invalid(d), vmin=vmin, vmax=vmax, cmap=cmap, shading="flat")
    ax.set_facecolor("0.88"); ax.set_aspect("equal"); ax.grid(False)
    if box is not None:
        ax.set_xlim(*box[:2]); ax.set_ylim(*box[2:])
    return h


# ----------------------------------------------------------------------------
# Plot style
# ----------------------------------------------------------------------------
def use_style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.grid": True, "grid.alpha": 0.3, "font.size": 10,
                         "axes.titlesize": 11, "legend.fontsize": 8, "figure.dpi": 90})
