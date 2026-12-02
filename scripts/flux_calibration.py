import numpy as np
from astropy.io import fits
from scipy.interpolate import make_smoothing_spline
from scipy.ndimage import median_filter
import matplotlib.pyplot as plt
from pathlib import Path
import glob
import os

from .fiber_coadd import select_fibers_by_completeness
from .dither_combine import clip_edges_mask

# -------- filepath params ----------
this_dir = Path(__file__).resolve().parent     # .../post_reduction_processing/scripts
proj_dir = this_dir.parent                     # .../post_reduction_processing

data_dir = proj_dir / 'data'
output_dir = proj_dir / 'outputs'
plot_dir = output_dir / 'plots'

os.makedirs(plot_dir, exist_ok=True)
plot_flux_cal_dir = os.path.join(plot_dir, 'flux_calibration')
os.makedirs(plot_flux_cal_dir, exist_ok=True)
rayner_dir = data_dir / 'Rayner_standard_data'
throughput_curve_dir = output_dir / 'throughput_curves'
os.makedirs(throughput_curve_dir, exist_ok=True)
processed_data_dir = output_dir / 'processed_data'
os.makedirs(processed_data_dir, exist_ok=True)
# -----------------------------------

# physical constants
h_plank_const = 6.63e-34  # [J * s]
lightspeed = 3e8         # [m / s]

# SALT pupil geometry
mirror_collecting_area = ((11 / 2)**2 * np.pi) - ((3 / 2)**2 * np.pi)   # [m^2]
# grating dispersion [nm/pixel]
dispersion_map = {37.0: 0.06869, 29.5: 0.07449, 25.0: 0.07795, 50.0: 0.05529}
# rounded grating angle and associated tags
GA_tag = {25.0: 'GA25', 29.5: 'GA295', 37.0: 'GA37', 50.0: 'GA50'}
# throughput smoothing spline: follows instrumental features (e.g. the ~5% dip at 10580 A) but not stellar lines
throughput_spline_lam = 20000


def read_spec_phot_standard(obj_name, std_star_directory=rayner_dir):
    '''
    Read spec-phot standard FITS (from Rayner+2009): wave [A], flux [W/m^2/um], err
    '''
    obj_name_txt = obj_name.replace(' ', '')
    path = os.path.join(std_star_directory, f'*{obj_name_txt}.fits')
    file = glob.glob(path)[0]

    with fits.open(file) as hdul:
        h = hdul[0].header
        d = hdul[0].data

    spec_phot_dict = {'wave': d[0] * 1e4, 
                      'flux': d[1], 
                      'err': d[2],
                      'object': h['OBJECT'].replace('HD ', 'HD-')
                      }
    
    return spec_phot_dict


def compute_throughput(spec_phot_obs, spec_phot_name,
                       completeness=0.90, cut=5000.0, smooth=15, lam=throughput_spline_lam,
                       cutw=81, cutw2=None, fibfil=0.62):
    '''
    Compute system throughput = observed_star / spec-phot standard,
    fit with a smoothing spline.
    '''
    # --- read both spectra via the helper readers ---
    std = read_spec_phot_standard(spec_phot_name)  # reference (Rayner) spectrum

    data = spec_phot_obs['flux'].astype(float)
    wave = spec_phot_obs['wave']
    GA = spec_phot_obs['grating_angle']
    ga_r = round(GA, 1)
    # texp = spec_phot_obs['ngroups'] * ft if spec_phot_obs['ngroups'] is not None else np.nan
    texp = spec_phot_obs['exptime']

    # mask extreme pixels
    data[(data > cut) | (data < -cut)] = np.nan

    # select + sum fibers up to a target flux completeness
    ws = select_fibers_by_completeness(data, completeness=completeness)
    sumf = np.nansum(data[ws, :], axis=0)

    # --- reference standard -> J/pixel on obs grid ---
    telarea = mirror_collecting_area * (spec_phot_obs['pupil_start'] + spec_phot_obs['pupil_end']) / 2.0
    sdisp = dispersion_map[ga_r] / 1000.0
    rflux2 = std['flux'] * telarea * sdisp * texp
    rflux3 = np.interp(wave, std['wave'], rflux2)

    # --- observed star -> J/pixel ---
    Jenergy_w = h_plank_const * lightspeed / (wave * 1e-10)
    oflux = sumf * Jenergy_w * texp * spec_phot_obs['gain'] / fibfil

    # trim edges, smooth
    if cutw2 is None:
        cutw2 = 113 if ga_r == 50.0 else 80
    wave_cut = wave[cutw:-cutw2]
    cflux = oflux / rflux3
    cflux_cut = cflux[cutw:-cutw2]

    finite = np.isfinite(cflux_cut) & np.isfinite(wave_cut)
    spl = make_smoothing_spline(wave_cut[finite], cflux_cut[finite], lam=lam)
    throughput = spl(wave_cut)

    kernel = np.ones(smooth) / smooth
    soflux = np.convolve(oflux[cutw:-cutw2], kernel, mode='same')

    throughput_dict = {
        'wave': wave_cut, 
        'throughput': throughput,
        'GA': GA, 
        'ga_tag': GA_tag.get(ga_r, f'GA{ga_r:g}'),
        'std_name': std['object'], 
        'obs_name': spec_phot_obs['object'],
        'cfw': spec_phot_obs['cfw'],
        'wave_full': wave, 
        'ratio': cflux, 
        'cutw': cutw, 
        'cutw2': cutw2,
        'rflux3': rflux3,
        'soflux': soflux,
        'oflux': oflux,
        'fibers': ws,
        'completeness': completeness
    }

    return throughput_dict


def save_throughput(result, outdir=throughput_curve_dir):
    '''
    Write the throughput curve to a CSV in post_reduction_processing/throughput_curves.
    '''
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    fname = outdir / f"{result['std_name']}_{result['ga_tag']}_throughput.csv"
    np.savetxt(fname, np.column_stack((result['wave'], result['throughput'])), fmt='%f', delimiter=',')
    print(f'\n\nwrote throughput curve: {fname}')
    return fname


def plot_throughput_fit(result, obj_dict, savepath=plot_flux_cal_dir, obs_date=None, show=True):
    r = result
    cutw, cutw2 = r['cutw'], r['cutw2']
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(r['wave'], r['ratio'][cutw:-cutw2], lw=0.8, color='#6399bb', label='ratio (obs / Rayner)')
    ax.plot(r['wave'], r['throughput'], color='black', ls='dashed', lw=1.5, label='spline throughput')

    ax.set_title(f"Rayner: {r['std_name'].replace('HD-', 'HD ')}  GA={r['GA']:.1f}", fontsize=13)
    ax.set_xlabel(r'Wavelength [$\AA$]', fontsize=13)
    ax.set_ylabel('throughput', fontsize=13)
    kept = r['wave'][clip_edges_mask(r['wave'])]   # final product trims these edges off -- don't let them dominate the view
    ax.set_xlim(kept.min(), kept.max())
    ax.legend(fontsize=11)
    plt.tight_layout()
    if savepath:
        save_dir = os.path.join(savepath, obs_date, obj_dict['exposure_id']) if obs_date else os.path.join(savepath, obj_dict['exposure_id'])
        os.makedirs(save_dir, exist_ok=True)

        filename = os.path.join(save_dir, 'throughput_computation.png')
        plt.savefig(filename, dpi=500, bbox_inches='tight')
    plt.show() if show else plt.close()


def plot_throughput_validation(result, obj_dict, savepath=plot_flux_cal_dir, obs_date=None, show=True):
    '''
    Apply throughput back to the standard as validation.
    '''
    r = result
    std_cal = r['soflux'] / r['throughput']
    rflux_cut = np.interp(r['wave'], r['wave_full'], r['rflux3'])
    ratio = std_cal / rflux_cut

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5, 4), sharex=True, gridspec_kw={'height_ratios': [3, 1], 'hspace': 0})
    ax1.step(r['wave'], std_cal, where='mid', lw=0.8, color='black', label='flux-calibrated')
    ax1.step(r['wave'], rflux_cut, where='mid', color='#6399bb',  lw=0.8, linestyle='dashed', label='reference (Rayner+2009)')

    ax1.set_ylabel('Flux [J/pixel]', fontsize=12, labelpad=15)
    ax1.set_ylim(min(rflux_cut) * 0.99, max(rflux_cut) * 0.99)
    ax1.tick_params(axis='both', labelsize=8)
    ax1.legend(fontsize=9, loc='lower left')
    ax1.set_title(r['std_name'].replace('HD-', 'HD '), fontsize=12, pad=12)
    ax2.scatter(r['wave'], ratio, marker='o', s=0.1, color='black', zorder=1)
    ax2.axhline(1, color='grey', lw=1, zorder=0)
    ax2.set_ylim(0.85, 1.15)
    ax2.set_ylabel('ratio', fontsize=12, labelpad=15)
    ax2.set_xlabel(r'Wavelength [$\AA$]', fontsize=12, labelpad=15)
    ax2.tick_params(axis='both', labelsize=8)
    kept = r['wave'][clip_edges_mask(r['wave'])]   # final product trims these edges off -- don't let them dominate the view
    ax2.set_xlim(kept.min(), kept.max())
    plt.tight_layout()
    if savepath:
        save_dir = os.path.join(savepath, obs_date, obj_dict['exposure_id']) if obs_date else os.path.join(savepath, obj_dict['exposure_id'])
        os.makedirs(save_dir, exist_ok=True)

        filename = os.path.join(save_dir, 'throughput_validation.png')
        plt.savefig(filename, dpi=500, bbox_inches='tight')
    plt.show() if show else plt.close()


def load_throughput(throughput_file):
    curve = np.genfromtxt(throughput_file, delimiter=',')
    return curve[:, 0], curve[:, 1]


def same_night_throughput(telluric_fit, specphot, throughput_file, obs_date, grating_angle, outdir=throughput_curve_dir, plot=True):
    '''
    Throughput with the spec-phot standard's absolute level and the same-night telluric standard's response shape.

    telluric_fit: same-night star-model telluric fit (observed and true star spectra, transmission, hydrogen-line mask).
    specphot: compute_throughput result of the spec-phot standard (for the plot).
    Returns the written throughput file.
    '''
    tw, tv = load_throughput(throughput_file)
    energy = h_plank_const * lightspeed / (tw * 1e-10)

    # Same-night response: observed / (transmission x true spectrum), in energy units, on the spec-phot wavelengths
    wave = telluric_fit['wave']
    transmission = telluric_fit['transmission']
    with np.errstate(invalid='ignore', divide='ignore'):
        response = telluric_fit['star_flux'] / (transmission * telluric_fit['true_flux'])
    tell_spec = np.interp(tw, wave, response) * energy
    # Smoothed as the spec-phot throughput; hydrogen lines and strong telluric absorption left out
    good = np.interp(tw, wave, (telluric_fit['mask_recomb'] & (transmission > 0.5)).astype(float)) == 1
    good &= np.isfinite(tell_spec) & (tell_spec > 0)
    shape = make_smoothing_spline(tw[good], tell_spec[good], lam=throughput_spline_lam)(tw)
    # Absolute level from the spec-phot standard
    keep = clip_edges_mask(tw) & np.isfinite(shape) & (shape > 0) & np.isfinite(tv) & (tv > 0)
    scale = np.median(tv[keep] / shape[keep])
    throughput = scale * shape

    fname = Path(outdir) / f'{Path(throughput_file).stem}_{obs_date}.csv'
    np.savetxt(fname, np.column_stack((tw, throughput)), fmt='%f', delimiter=',')
    print(f'\n\nwrote same-night throughput curve: {fname}')

    if plot:
        tell_spec = scale * tell_spec
        # Spec-phot name from the throughput file (<name>_<GA tag>_throughput.csv)
        std_name = Path(throughput_file).stem.split('_')[0].replace('-', ' ')
        std_spec = np.interp(tw, specphot['wave_full'], specphot['ratio']) if specphot is not None else None
        plot_throughput_curves(tw, tv, std_spec, tell_spec, throughput, f'{std_name} GA{grating_angle:g}',
                        f'{telluric_fit["name"]} GA{grating_angle:g}', obs_date, show=False)

    return fname


def plot_throughput_curves(wave, throughput_std, std_spec, tell_spec, throughput, std_label, tell_label, obs_date, savepath=plot_flux_cal_dir, show=True):
    '''
    Top: spec-phot standard and same-night telluric standard spectra (faint) and the throughput T(lambda) applied.
    Bottom: T(lambda) / spec-phot throughput.
    '''
    kept = clip_edges_mask(wave)
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 6), sharex=True, gridspec_kw={'height_ratios': [3, 1], 'hspace': 0})

    if std_spec is not None:
        ax1.plot(wave, std_spec, color='#9a8c98', lw=0.6, alpha=0.3)
    ax1.plot(wave, tell_spec, color='#86aa8d', lw=0.6, alpha=0.3)
    ax1.plot(wave, throughput_std, color='#9a8c98', lw=1.2, label=std_label)
    ax1.plot(wave, throughput, color='black', lw=1.5, label=rf'$T(\lambda)$: {tell_label} shape')
    lo, hi = np.nanpercentile(np.concatenate([throughput_std[kept], throughput[kept]]), [0, 100])
    ax1.set_ylim(lo - 0.15 * (hi - lo), hi + 0.15 * (hi - lo))
    ax1.set_ylabel('throughput', fontsize=15, labelpad=15)
    ax1.legend(fontsize=11, loc='lower right')

    ax2.plot(wave, throughput / throughput_std, color='black', lw=1.0)
    ax2.axhline(1, color='grey', lw=0.8, ls='dashed')
    ax2.set_ylabel('ratio', fontsize=15, labelpad=15)
    ax2.set_xlabel(r'Wavelength [$\AA$]', fontsize=15, labelpad=15)
    ax2.set_xlim(wave[kept].min(), wave[kept].max())

    save_dir = os.path.join(savepath, obs_date)
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, 'throughput.png'), dpi=500, bbox_inches='tight')
    plt.show() if show else plt.close()


def telescope_area(pupil_start, pupil_end):
    '''
    Effective collecting area [m^2] from pupil start to end.
    '''
    obsap = (pupil_start + pupil_end) / 2.0
    telarea = mirror_collecting_area * obsap
    return telarea


def flux_calibrate(wave, flux, sigma, throughput_wave, throughput_values,
                   gain, texp, pupil_start, pupil_end, cdelt1, fibfil=0.62):
    '''
    Convert counts/s spectrum to flux density F_lambda.

    wave (1D arr): wavelength grid [A]
    flux, sigma (arr): counts/s and its error; 1D or 2D (fiber, wave)
    throughput_wave/_values: system throughput curve (dimensionless)
    gain [e-/count], texp [s], pupil_start/end, cdelt1 [A/pixel]

    Returns (F_lambda, F_lambda_err), same shape as flux.
    '''
    # photon energy per wavelength bin
    Jenergy_w = h_plank_const * lightspeed / (wave * 1e-10)  # [J / photon]
    scale = Jenergy_w * texp * gain / fibfil                 # [J * s / count]
    F_jy = flux * scale       # [J/pixel]
    F_err_jy = sigma * scale  # ''

    # divide by throughput
    thru = np.interp(wave, throughput_wave, throughput_values)
    good = thru > 0
    F_jy_corr = np.full_like(F_jy, np.nan, dtype=np.float64)
    F_err_jy_corr= np.full_like(F_err_jy, np.nan, dtype=np.float64)
    F_jy_corr[..., good] = F_jy[..., good] / thru[..., good]  # using ellipses to allow for 2D and 1D input
    F_err_jy_corr[..., good] = F_err_jy[..., good] / thru[..., good]

    # J/pixel -> F_lambda: divide out time, area, dispersion
    telarea = telescope_area(pupil_start, pupil_end)
    denom = telarea * texp * cdelt1
    F_si = F_jy_corr / denom          # [W/m^2/A]
    F_err_si = F_err_jy_corr / denom   # ''

    # convert to cgs units
    F_cgs = F_si * 1e3           # [erg/s/cm^2/A]
    F_err_cgs = F_err_si * 1e3   # ''

    return F_cgs, F_err_cgs
    

def flux_calibrate_exposure(wave, flux, sigma, exp, throughput_file, fibfil=0.62):
    '''
    Flux-calibrate using metadata from a get_reduced_exposures() dict.

    exp: dict with 'gain','exptime','pupil_start','pupil_end','grating_angle',
         and 'ssc'/'sci_header' for CDELT1.
    '''
    tw, tv = load_throughput(throughput_file)
    cdelt1 = float(exp['ssc']['sci_header']['CDELT1'])

    F, Ferr = flux_calibrate(wave, flux, sigma, tw, tv,
                             gain=exp['gain'], texp=exp['exptime'], 
                             pupil_start=exp['pupil_start'], pupil_end=exp['pupil_end'],
                             cdelt1=cdelt1, fibfil=fibfil)
    return F, Ferr

def resolution_from_header(specres_header, wave):
    deg = specres_header['SPRESDEG']
    coeff = [specres_header[f'SPRESC{p}'] for p in range(deg, -1, -1)]  # highest-order first
    wave = np.asarray(wave, dtype=float)
    fwhm = np.polyval(coeff, wave)
    R = wave / fwhm
    return R


def plot_throughput(throughput_wave, throughput_values, wave_range=None, title='', show=True):
    '''
    Plot the system throughput curve, optionally restricted to a data range.
    '''
    fig, ax = plt.subplots(figsize=(9, 3.5))
    ax.plot(throughput_wave, throughput_values, color='black', lw=1.2)
    ax.set_xlabel(r'Wavelength [$\AA$]', fontsize=13)
    ax.set_ylabel('throughput', fontsize=13)
    ax.set_title(title, fontsize=13, pad=15)
    if wave_range is not None:
        ax.axvspan(*wave_range, color='grey', alpha=0.15, label='data coverage')
        ax.legend(fontsize=10)
    plt.tight_layout()
    plt.show() if show else plt.close()


def plot_flux_calibration(wave, counts, counts_err, flux_cal, flux_cal_err, gpcnt_wave, gpcnt_arr, obj_dict, title='', savepath=plot_flux_cal_dir, obs_date=None, smooth=5, show=True):
    '''
    Two-panel flux-calibration diagnostic for a single spectrum.
      top:    input counts/s (+ 1-sigma band, smoothed overlay)
      bottom: flux-calibrated F_lambda (+ 1-sigma band, smoothed overlay)

    wave (1D arr): wavelength [A]
    counts, counts_err (1D arr): input spectrum, counts/s
    flux_cal, flux_cal_err (1D arr): calibrated spectrum
    '''

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(10, 6), sharex=True, gridspec_kw={'height_ratios': [3, 3, 1], 'hspace': 0})
    ax1.set_title(title, fontsize=15, pad=15)

    # top: counts/s
    ax1.fill_between(wave, counts - counts_err, counts + counts_err, step='mid', color='#6399bb', alpha=0.1, linewidth=0.5, zorder=0)
    counts_smooth = median_filter(counts, size=smooth)
    ax1.step(wave, counts, where='mid', color='#9a8c98', alpha=0.4, lw=0.5, zorder=1)
    ax1.step(wave, counts_smooth, where='mid', color='#9a8c98', lw=1.2, zorder=2, label='reduced, telluric-corrected')
    ax1.set_ylabel('counts / s', fontsize=13, labelpad=15)
    mean_gp = np.mean(gpcnt_arr)
    good_pix = gpcnt_arr >= 0.5 * mean_gp   # drop columns where most fibers were flagged bad -- these are the deep spikes, not real signal
    finite_c = counts[np.isfinite(counts) & good_pix]
    if finite_c.size:
        lo, hi = np.nanpercentile(finite_c, [4, 99.8])
        pad = 0.2 * (hi - lo)
        ax1.set_ylim(lo - pad, hi + pad)
    ax1.legend(fontsize=11, loc='upper right')

    # middle: flux calibrated
    ax2.fill_between(wave, flux_cal - flux_cal_err, flux_cal + flux_cal_err, step='mid', color='black', alpha=0.1, linewidth=0.5, zorder=0)
    flux_cal_smooth = median_filter(flux_cal, size=smooth)
    ax2.step(wave, flux_cal, where='mid', color='#86aa8d', alpha=0.2, lw=0.5, zorder=1)
    ax2.step(wave, flux_cal_smooth, where='mid', color='#86aa8d', lw=1.2, zorder=2, label='and flux calibrated')
    ax2.set_ylabel(r'$F_\lambda$ [erg/s/cm$^2$/$\AA$]', fontsize=13, labelpad=15)
    ax2.set_xlabel(r'Observed Wavelength [$\AA$]', fontsize=13, labelpad=15)
    finite_f = flux_cal[np.isfinite(flux_cal) & good_pix]
    if finite_f.size:
        lo, hi = np.nanpercentile(finite_f, [4, 99.8])
        pad = 0.2 * (hi - lo)
        ax2.set_ylim(lo - pad, hi + pad)
    ax2.legend(fontsize=11, loc='upper right')

    # bottom: good pixel counts
    ax3.step(gpcnt_wave, gpcnt_arr, where='mid', color='grey', alpha=0.8, linewidth=0.6)
    ax3.fill_between(gpcnt_wave, 0, gpcnt_arr, step='mid', color='black', alpha=0.15)
    ax3.set_ylabel('# good pixels', fontsize=10, labelpad=18)
    ax3.set_xlabel(r'Observed Wavelength [$\AA$]', fontsize=15, labelpad=15)
    kept = wave[clip_edges_mask(wave)]   # final product trims these edges off -- don't let them dominate the view
    ax3.set_xlim(kept.min(), kept.max())

    plt.tight_layout()
    if savepath:
        save_dir = os.path.join(savepath, obs_date, obj_dict['exposure_id']) if obs_date else os.path.join(savepath, obj_dict['exposure_id'])
        os.makedirs(save_dir, exist_ok=True)

        filename = os.path.join(save_dir, 'telluric_corr_and_flux_cal.png')
        plt.savefig(filename, dpi=500, bbox_inches='tight')
    plt.show() if show else plt.close()