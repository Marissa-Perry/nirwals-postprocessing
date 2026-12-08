import argparse
import contextlib
import numpy as np
import os
import sys
from datetime import datetime

from ..scripts.get_NIRWALS_DRP_products import (get_reduced_exposures, get_reduced_spectra, plot_science_reduction_results, plot_ext_spectra_dir)
from ..scripts.telluric_correction import (query_star_properties, rayner_std_spec, fit_telluric_star_model, fit_telluric_poly_model, apply_telluric_model, plot_star_telluric_model_fit, plot_poly_telluric_model_fit, plot_telluric_correction, plot_tell_corr_dir)
from ..scripts.flux_calibration import (compute_throughput, save_throughput, same_night_throughput, flux_calibrate_exposure, plot_throughput_curve, plot_throughput_validation, plot_flux_calibration, processed_data_dir, plot_flux_cal_dir)
from ..scripts.dither_combine import (combine_dithers, plot_fiber_map, plot_cube_image, plot_coadded_spectrum, clip_edges_mask)
from ..scripts.data_products import write_postprocessed_fits, write_1d_fits
from ..scripts.fiber_coadd import (select_fibers_by_peak_snr, coadd_fibers, half_light_radius_rough_estimate, coadd_fibers_averaged, select_snr_fibers, select_brightest_fibers, saturated_fibers, plot_fiber_selection, plot_cumulative_flux_coadd)
from ..scripts.bitmask import (MASK_BADPIX, MASK_SKYLINE, MASK_LOWTELL, MASK_DONOTUSE, DONOTUSE_BITS, TELL_MIN, SKY_NSIG, N_FWHM)

HE_I_LINES = [10314.0]

# ----------------------------------------------------------------------
# run logging (mirror stdout to a per-night log file)
# ----------------------------------------------------------------------
class _Tee:
    """Write to several streams at once, so prints reach the terminal and the log file."""
    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self._streams:
            s.flush()


@contextlib.contextmanager
def tee_stdout_to_log(log_path):
    """
    Mirror everything printed to stdout into log_path (creating parent dirs)
    while still printing to the terminal; restore stdout on exit. Note: this
    captures stdout only -- uncaught tracebacks go to stderr and won't appear
    in the log.
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logfile = open(log_path, 'w')
    original = sys.stdout
    sys.stdout = _Tee(original, logfile)
    try:
        yield
    finally:
        sys.stdout = original
        logfile.close()


# ----------------------------------------------------------------------
# raw extracted-spectra diagnostics
# ----------------------------------------------------------------------
def plot_reduced_1D_spectra(obs_date):
    """
    Save per-fiber diagnostic plots (raw 'a', continuum fit 'cf', reduced
    'ssc', plus good-pixel count) for every exposure on obs_date -- the
    notebook's plot_science_reduction_results() step, run at the start of
    the reduction.

    Skipped if outputs/plots/NIRWALS_DRP_reduced_spectra/<obs_date>/ already
    exists, so re-running the reduction doesn't overwrite existing plots.
    """
    date_dir = os.path.join(plot_ext_spectra_dir, obs_date)
    if os.path.isdir(date_dir):
        print(f'Reduced 1D spectra already plotted for {obs_date} -- skipping ({date_dir})')
        return
    print(f'Plotting raw extracted spectra for {obs_date} ...')
    plot_science_reduction_results(obs_date)


# ----------------------------------------------------------------------
# target / standard identification 
# ----------------------------------------------------------------------
def identify_target_and_standard(exposures, exclude=('SKY', 'ARC')):
    """
    Auto-identify which object(s) on a night are the science target vs. a
    standard star, purely from exposure counts: the object with the most 
    exposures is assumed to be the (possibly dithered) science target. 
    If a second object is present, it's assumed to be a standard.

    Returns (target_name, target_exps, standard_name (or None), standard_exps).
    """
    by_object = {}
    for e in exposures.values():

        object_name = e['object']
        exp_type = e['exp_type']

        # First exclude ARC exposures
        if object_name in exclude:
            continue

        # Exclude associated Sky frames (they use the same 'object' name as the target)
        if exp_type != 'Science':
            continue
        by_object.setdefault(object_name, []).append(e)

    if len(by_object) == 0:
        raise ValueError('No non-ARC Science exposures found on this night.')

    # only one science observation
    if len(by_object) == 1:
        name = next(iter(by_object))

        return name, by_object[name], None, []

    # science + standard star observation
    if len(by_object) == 2:
        (n1, e1), (n2, e2) = sorted(by_object.items(), key=lambda kv: -len(kv[1]))  # science target should have longest exposure time

        if len(e1) == len(e2):
            raise ValueError(
                f'Found two objects ({n1}, {n2}) with the same number of '
                'Science exposures on this night -- cannot auto-identify '
                'which is the science target from exposure counts alone.'
            )

        return n1, e1, n2, e2

    raise ValueError(
        f'Found {len(by_object)} Science objects on this night '
        f'({sorted(by_object)}) -- auto-identification only supports one or two.'
    )


def pick_matching_grating_angle(candidates, target_GA):
    """
    Restrict a list of exposures to those sharing the science target's grating angle.
    """
    return [e for e in candidates if round(e['grating_angle'], 1) == round(target_GA, 1)]


def coadd_bright_fibers_with_ivar(flux_all, sigma_all):
    """
    Co-add fibers brightest-first, up to the fiber count that maximizes cumulative SNR.

    NOTE: this is the fiber-selection step used only to build the 1D input to the telluric-fitting routines
    """
    fibers = select_fibers_by_peak_snr(flux_all, sigma_all)
    flux, sigma = coadd_fibers(flux_all, sigma_all, fibers)

    gpm = np.isfinite(flux) & np.isfinite(sigma) & (sigma > 0)
    ivar = np.zeros_like(flux)
    ivar[gpm] = 1.0 / sigma[gpm] ** 2
    gpm &= np.isfinite(ivar) & (ivar < 1e40)  # drop inf ivar

    return flux, sigma, ivar, gpm, fibers


# ----------------------------------------------------------------------
# telluric correction
# ----------------------------------------------------------------------
def fit_telluric_star(standard_exp, standard_name, standard_exposures, polyorder=8, hydrogen_mask_wid=35., disp=False, plot=True, obs_date=None, std_spec=None):
    """
    Star-model telluric fit to a co-added telluric-standard star spectrum.
    std_spec, if given, is used as the star's true spectrum instead of a SIMBAD/Schmidt-Kaler lookup.
    """
    star_props = None if std_spec is not None else query_star_properties(standard_name)
    wave, flux_all, sigma_all, ifu_ids = get_reduced_spectra(standard_exp, standard_exposures)
    # Saturated fibers carry readout-channel discontinuities: left out of the co-add
    saturated = saturated_fibers(flux_all, standard_exp['exptime'], clip_edges_mask(wave))
    if saturated.any():
        print(f'\n\n{standard_name}: {saturated.sum()} saturated fiber(s) left out of the co-add (IFU {list(np.asarray(ifu_ids)[saturated])})', end='\n\n')
    unsaturated = np.flatnonzero(~saturated)
    flux, sigma, ivar, gpm, fibers = coadd_bright_fibers_with_ivar(flux_all[unsaturated], sigma_all[unsaturated])
    fibers = unsaturated[fibers]
    gpm = gpm & clip_edges_mask(wave)   # trim detector edges (same clip applied to the final product for target)
    no_he = np.ones(wave.size, dtype=bool)
    # He I lines in O to mid-B stars only
    sp_type = star_props['sp_type'] if star_props is not None else ''
    hot = sp_type[:1] == 'O' or (sp_type[:1] == 'B' and sp_type[1:2].isdigit() and int(sp_type[1]) <= 5)
    for line in (HE_I_LINES if hot else []):
        no_he &= np.abs(wave - line) > hydrogen_mask_wid
    gpm &= no_he
    median_specres = np.median(standard_exp['ssc']['spec_res'])   # get the median spectral resolution for center of model bounds
    upper_specres_frac = max(standard_exp['ssc']['spec_res']) / median_specres  # fractional bound edges for model
    lower_specres_frac = min(standard_exp['ssc']['spec_res']) / median_specres  # ''

    fit = fit_telluric_star_model(flux, wave, ivar, gpm, star_props,
                                  standard_exp['airmass'], standard_exp['exptime'],
                                  resln_guess=median_specres,
                                  resln_frac_bounds=(lower_specres_frac, upper_specres_frac),
                                  polyorder=polyorder, hydrogen_mask_wid=hydrogen_mask_wid, disp=disp, std_spec=std_spec)
    # He I windows shaded with the hydrogen lines
    fit['mask_recomb'] = fit['mask_recomb'] & no_he

    if plot:
        plot_star_telluric_model_fit(wave, flux, fit, standard_exp, star_sigma=sigma, obs_date=obs_date, show=False)
        plot_fiber_selection(flux_all, fibers, standard_exp, label='peak SNR', savepath=plot_tell_corr_dir,
                             filename='telluric_fiber_selection.png', ifu_id=ifu_ids, obs_date=obs_date, show=False)
        plot_cumulative_flux_coadd(flux_all, sigma_all, standard_exp, savepath=plot_tell_corr_dir,
                                   filename='telluric_cumulative_flux_coadd.png', n_fib_coadd=len(fibers),
                                   obs_date=obs_date, show=False)

    return fit


def fit_telluric_poly(target_exp, target_exposures, polyorder=3, disp=False, plot=True, obs_date=None):
    """
    Poly-model telluric fit, fit directly to a co-added spectrum (target or spec-phot standard).
    """
    wave, flux_all, sigma_all, ifu_ids = get_reduced_spectra(target_exp, target_exposures)
    flux, sigma, ivar, gpm, fibers = coadd_bright_fibers_with_ivar(flux_all, sigma_all)
    gpm = gpm & clip_edges_mask(wave)   # trim detector edges (same clip applied to the final product for target)
    median_specres = np.median(target_exp['ssc']['spec_res'])   # get the median spectral resolution for center of model bounds
    upper_specres_frac = max(target_exp['ssc']['spec_res']) / median_specres  # fractional bound edges for model
    lower_specres_frac = min(target_exp['ssc']['spec_res']) / median_specres  # ''


    fit = fit_telluric_poly_model(flux, wave, ivar, gpm,
                                  target_exp['airmass'], target_exp['exptime'], 
                                  resln_guess=median_specres, 
                                  resln_frac_bounds=(lower_specres_frac, upper_specres_frac),
                                  polyorder=polyorder, disp=disp)
    if plot:
        plot_poly_telluric_model_fit(wave, flux, fit, target_exp, star_sigma=sigma, obs_date=obs_date, show=False)
        plot_fiber_selection(flux_all, fibers, target_exp, label='peak SNR', savepath=plot_tell_corr_dir,
                             filename='telluric_fiber_selection.png', ifu_id=ifu_ids, obs_date=obs_date, show=False)
        plot_cumulative_flux_coadd(flux_all, sigma_all, target_exp, savepath=plot_tell_corr_dir,
                                   filename='telluric_cumulative_flux_coadd.png', n_fib_coadd=len(fibers),
                                   obs_date=obs_date, show=False)
    return fit


def resolve_telluric_correction(args, obs_date_exposures, target_name, sci_exposures):
    """
    If --telluric-standard-date is passed, Identify a telluric-standard observation 
    and fit the telluric transmission curve; otherwise fall back to fitting the 
    science target's own spectrum.
    """
    if not args.telluric_standard_date:
        print(f"\n\nTelluric correction: no --telluric-standard-date given -- fitting {target_name}'s "
              'own spectrum with PypeIt poly model', end='\n\n')
        return fit_telluric_poly(sci_exposures[0], obs_date_exposures, polyorder=args.target_polyorder, obs_date=args.obs_date)

    if args.telluric_standard_date == args.obs_date:
        tell_exposures = obs_date_exposures
        _, _, standard_name, standard_exps = identify_target_and_standard(obs_date_exposures)
        if standard_name is None:
            raise ValueError(
                f'--telluric-standard-date matches obs_date, but only one object was found on '
                f'{args.obs_date} -- expected a science target and a separate standard.'
            )
    else:
        tell_exposures = get_reduced_exposures(args.telluric_standard_date)
        standard_name, standard_exps, extra_name, _ = identify_target_and_standard(tell_exposures)
        if extra_name is not None:
            raise ValueError(
                f'Expected a single telluric-standard object on {args.telluric_standard_date}, '
                f'found two: {standard_name}, {extra_name}.'
            )

    matches = pick_matching_grating_angle(standard_exps, sci_exposures[0]['grating_angle'])
    if not matches:
        raise ValueError(
            f'No {standard_name} exposure on {args.telluric_standard_date} matches the science '
            f'grating angle {round(sci_exposures[0]["grating_angle"], 1)}.'
        )
    standard_exp = matches[0]
    print()
    print('----------')
    print('TELLURIC STANDARD')
    print()
    for i, match in enumerate(matches):

        print(f'matches[{i}] file:', match['a']['filename'])
        print(f'matches[{i}] EXPTYPE:', match['a']['exp_type'])
        print(f'matches[{i}] EXPTIME:', match['a']['exptime'])
        print()
    print()
    print('----------')
    print()

    print(f'\n\nTelluric correction: fitting standard {standard_name} ({args.telluric_standard_date}) with PypeIt star model', end='\n\n')
    fit = fit_telluric_star(standard_exp, standard_name, tell_exposures, polyorder=args.telluric_standard_polyorder, obs_date=args.obs_date)
    return fit


# ----------------------------------------------------------------------
# flux calibration
# ----------------------------------------------------------------------
def get_throughput_file(sci_exposures, args, plot=True):
    """
    If --specphot-date is passed, derive the throughput curve and return its file and the compute_throughput result.
    Otherwise, returns None, None.
    """
    if not args.specphot_date:
        print('\n\nFlux calibration: no --specphot-date given -- skipping flux calibration. '
              'Output will be in counts/s rather than absolute flux units.', end='\n\n')
        return None, None

    specphot_exposures = get_reduced_exposures(args.specphot_date)
    specphot_name, specphot_exps, extra_name, _ = identify_target_and_standard(specphot_exposures)
    if extra_name is not None:
        raise ValueError(
            f'Expected a single spec-phot standard object on {args.specphot_date}, '
            f'found two: {specphot_name}, {extra_name}.'
        )

    matches = pick_matching_grating_angle(specphot_exps, sci_exposures[0]['grating_angle'])
    if not matches:
        raise ValueError(
            f'No {specphot_name} exposure on {args.specphot_date} matches the science grating angle '
            f'{round(sci_exposures[0]["grating_angle"], 1)}.'
        )
    # Same camera filter as the science: the filter stays in the flat-fielded spectra
    cfw_matches = [e for e in matches if e['cfw'] == sci_exposures[0]['cfw']]
    if not cfw_matches:
        print(f'\n\nWARNING: no {specphot_name} exposure on {args.specphot_date} matches the science camera filter '
              f'({sci_exposures[0]["cfw"]}); using {matches[0]["cfw"]}.', end='\n\n')
    specphot_exp = (cfw_matches or matches)[0]
    print()
    print('----------')
    print('SPEC-PHOT')
    for i, match in enumerate(matches):

        print(f'matches[{i}] file:', match['a']['filename'])
        print(f'matches[{i}] EXPTYPE:', match['a']['exp_type'])
        print(f'matches[{i}] EXPTIME:', match['a']['exptime'])
        print()
    print()
    print('----------')
    print()

    print(f'\n\nFlux calibration: self-correcting spec-phot standard {specphot_name} ({args.specphot_date}) '
          'with PypeIt star model (Rayner+2009 spectrum), then computing throughput', end='\n\n')
    std_spec = rayner_std_spec(specphot_name)   # real spectrum in place of a Schmidt-Kaler lookup                                               no masking of hydrogen lines (Rayner spectrum captures them, unlike Pypeit spectra)
    specphot_fit = fit_telluric_star(specphot_exp, specphot_name, specphot_exposures, polyorder=args.specphot_polyorder, obs_date=args.obs_date, std_spec=std_spec, hydrogen_mask_wid=0)

    flux_dtype = specphot_exp['flux'].dtype
    # object-fiber-only flux/sigma, on a common wavelength grid
    wave, flux_all, sigma_all, ifu_ids = get_reduced_spectra(specphot_exp, specphot_exposures)
    res = apply_telluric_model(flux_all, sigma_all, wave, specphot_fit['transmission'], specphot_fit['wave'])
    specphot_exp['flux'] = res['flux'].astype(flux_dtype)
    specphot_exp['wave'] = wave

    throughput_result = compute_throughput(spec_phot_obs=specphot_exp, spec_phot_name=specphot_name)
    # Saturated fibers are kept for the absolute level, but may bias the throughput
    saturated = saturated_fibers(flux_all, specphot_exp['exptime'], clip_edges_mask(wave))[throughput_result['fibers']]
    if saturated.any():
        print(f'\n\nWARNING: {saturated.sum()} saturated fiber(s) in the {specphot_name} throughput co-add '
              f'(IFU {list(np.asarray(ifu_ids)[throughput_result["fibers"]][saturated])})', end='\n\n')

    if plot:
        # Replaced by the combined plot when the same-night telluric standard sets the shape
        if args.specphot_date == args.obs_date or args.telluric_standard_date != args.obs_date:
            plot_throughput_curve(throughput_result, specphot_exp, obs_date=args.obs_date, show=False)
        plot_throughput_validation(throughput_result, specphot_exp, obs_date=args.obs_date, show=False)
        plot_fiber_selection(specphot_exp['flux'], throughput_result['fibers'], specphot_exp,
                             label=f"{throughput_result['completeness']:.0%} completeness", savepath=plot_flux_cal_dir,
                             filename='throughput_fiber_selection.png', ifu_id=ifu_ids, obs_date=args.obs_date, show=False)
        plot_cumulative_flux_coadd(specphot_exp['flux'], res['sigma'], specphot_exp, savepath=plot_flux_cal_dir,
                                   filename='throughput_cumulative_flux_coadd.png', n_fib_coadd=len(throughput_result['fibers']),
                                   obs_date=args.obs_date, show=False)

    return save_throughput(throughput_result), throughput_result


# ----------------------------------------------------------------------
# per-exposure processing
# ----------------------------------------------------------------------
def process_single_exposure(sci_exp, exposures, telluric_fit, throughput_file=None, fibfil=0.62, plot=True, obs_date=None):
    """
    Apply telluric correction (and flux calibration, if throughput_file is given) to one science exposure's full per-fiber 2D spectrum.
    """
    wave, flux_all, sigma_all, ifu_ids = get_reduced_spectra(sci_exp, exposures)

    tcorr = apply_telluric_model(flux_all, sigma_all, wave, telluric_fit['transmission'], telluric_fit['wave'])
 
    tcorr_1d = tcorr_sigma_1d = None
    if plot:
        # Same fibers in every diagnostic co-add, so their ratio is the transmission
        raw_1d, raw_sigma_1d, _, _, coadd_fibers_1d = coadd_bright_fibers_with_ivar(flux_all, sigma_all)
        tcorr_1d, tcorr_sigma_1d = coadd_fibers(tcorr['flux'], tcorr['sigma'], coadd_fibers_1d)
        plot_telluric_correction(wave, raw_1d, tcorr_1d, sci_exp, raw_sigma=raw_sigma_1d, corr_sigma=tcorr_sigma_1d, obs_date=obs_date, show=False)
 
    if throughput_file is not None:
        flux, sigma = flux_calibrate_exposure(wave, tcorr['flux'], tcorr['sigma'], sci_exp, throughput_file)
        if plot:
            fluxcal_1d, fluxcal_sigma_1d = coadd_fibers(flux, sigma, coadd_fibers_1d)
            snr_fibers = select_snr_fibers(flux, sigma, clip_edges_mask(wave))
            m = sci_exp['ssc'].get('mask')
            if m is not None:
                m = np.asarray(m)
                good_fibers_1d = np.nansum(m[snr_fibers] == 0, axis=0)
            else:
                good_fibers_1d = np.zeros_like(wave)
            plot_flux_calibration(wave, tcorr_1d, tcorr_sigma_1d, fluxcal_1d, fluxcal_sigma_1d,
                                   good_fibers_1d, sci_exp, obs_date=obs_date, show=False)
    else:
        flux, sigma = tcorr['flux'], tcorr['sigma']
 
    # --- extra per-exposure products for the MaNGA-style 2D FITS (read from the reduced extensions) ---
    ssc = sci_exp['ssc']

    mask = ssc.get('mask')                                                        # (n_fib, n_wave), 1 = bad
    mask = np.asarray(mask) if mask is not None else None
    skycorr = ssc.get('skycorr')                                                  # (n_fib, n_wave) sky model, or None
    skycorr = np.asarray(skycorr) if skycorr is not None else None
    tellcorr = np.interp(wave, telluric_fit['wave'], telluric_fit['transmission'], left=np.nan, right=np.nan)  # 1D transmission
    specres = np.interp(wave, ssc['wave'], ssc['spec_res']) if ssc.get('spec_res') is not None else None

    # --- quality bitmask (NIRWALS_DRP_PIXELMASK) ---
    bitmask = np.zeros(flux.shape, dtype=np.int32)
    if mask is not None:
        bitmask[np.asarray(mask) != 0] |= MASK_BADPIX
    if skycorr is not None:
        sky1d = np.nanmedian(skycorr, axis=0)                       # sky brightness per wavelength
        base = np.nanmedian(sky1d)
        scat = 1.4826 * np.nanmedian(np.abs(sky1d - base))          # robust scatter (MAD)
        core = np.isfinite(sky1d) & (scat > 0) & (sky1d > base + SKY_NSIG * scat)
        # line wings: N_FWHM line FWHM on each side (one pixel without a spectral resolution)
        n_pix = 1
        if specres is not None:
            fwhm_pix = np.nanmedian(wave / specres) / np.nanmedian(np.diff(wave))
            n_pix = max(1, int(np.ceil(N_FWHM * fwhm_pix)))
        sky_line = core.copy()
        for k in range(1, n_pix + 1):
            sky_line[k:] |= core[:-k]
            sky_line[:-k] |= core[k:]
        bitmask[:, sky_line] |= MASK_SKYLINE
    low_tell = ~np.isfinite(tellcorr) | (tellcorr < TELL_MIN)
    bitmask[:, low_tell] |= MASK_LOWTELL
    bitmask[(bitmask & DONOTUSE_BITS) != 0] |= MASK_DONOTUSE

    obsinfo = {'exposure_id': sci_exp['exposure_id'], 'exptime': ssc.get('exptime'),
               'airmass': ssc.get('airmass'), 'gain': ssc.get('gain'), 'grating_angle': ssc.get('grating_angle')}

    return {'wave': wave, 'flux': flux, 'sigma': sigma,
            'exp': sci_exp, 'ifu_id': ifu_ids,
            'mask': bitmask, 'gpcnt': ssc.get('gpcnt'), 'skycorr': skycorr, 'tellcorr': tellcorr,
            'specres': specres, 'obsinfo': obsinfo}


def output_paths(ssc_file, obs_date, suffixes):
    """
    outputs/processed_data/<obs_date>/<original basename with 'ssc.fits'
    swapped for each of `suffixes`>, creating the directory if needed.
    """
    outdir = processed_data_dir / obs_date
    outdir.mkdir(parents=True, exist_ok=True)
    basename = os.path.basename(ssc_file)
    return [outdir / basename.replace('ssc.fits', suffix) for suffix in suffixes]


def write_combined_outputs(combined, obs_date, throughput_file, n_coadd_fibers=None, plot=True):
    """
    Write the combined data product (per-fiber spectra as the primary product,
    cube as a secondary) plus a quick-look 1D.
    n_coadd_fibers: co-add this many brightest fibers per exposure instead of those with median SNR > 3.
    """
    x, y = combined['x_arcsec'], combined['y_arcsec']

    ########## old half-light-radius aperture selection ################
    # (cx, cy), reff = half_light_radius_rough_estimate(combined['flux_all'], x, y)
    # inside = (x - cx) ** 2 + (y - cy) ** 2 <= reff ** 2
    # extract_info = {'method': 'fiber co-add', 'center': (cx, cy), 'radius': reff,
    #                 'n_fibers': int(inside.sum()), 'fibers_used': inside}
    # print(f"\n{extract_info['method']}: centre=({cx:.1f}, {cy:.1f}) arcsec, R_eff={reff:.1f}\", {combined['n_dither']} exposures, {extract_info['n_fibers']} fibers")
    #####################################################################
    
    wave_kept = clip_edges_mask(combined['wave'])  # exclude the dead edges from the fiber selection
    if n_coadd_fibers is not None:
        inside = select_brightest_fibers(combined['flux_all'], wave_kept, n_coadd_fibers, combined['n_dither'])
        method = f'fiber co-add'
    else:
        inside = select_snr_fibers(combined['flux_all'], combined['sigma_all'], wave_kept)  # fibers with median SNR > 3
        method = 'fiber co-add (SNR>3)'
    # flux-conserving co-add: sum in-region fibers per exposure, then ivar-average the exposures
    flux_1d, sigma_1d, ngood_1d = coadd_fibers_averaged(combined['flux_all'], combined['sigma_all'], inside, combined['n_dither'])
    extract_info = {'method': method, 'center': None, 'radius': None,
                    'n_fibers': int(inside.sum()), 'fibers_used': inside}

    print(f"\n{extract_info['method']}: {combined['n_dither']} exposures, {extract_info['n_fibers']} fibers")

    # Wavelength bitmask of the 1D co-add: no data at DONOTUSE
    wl_bits = np.zeros(combined['wave'].size, dtype=np.int32)
    if combined.get('mask_all') is not None:
        or_bits = np.bitwise_or.reduce(combined['mask_all'].astype(np.int32), axis=0)
        wl_bits[(or_bits & MASK_SKYLINE) != 0] |= MASK_SKYLINE
        wl_bits[(or_bits & MASK_LOWTELL) != 0] |= MASK_LOWTELL
    wl_bits[ngood_1d == 0] |= MASK_BADPIX
    wl_bits[(wl_bits & DONOTUSE_BITS) != 0] |= MASK_DONOTUSE

    if plot:
        plot_fiber_map(combined, obs_date, show=False)                              # raw IFU map with colorbar representing target flux
        plot_fiber_map(combined, obs_date, show=False, aperture_info=extract_info)  # same as above but with 1D co-added fibers highlighted
        plot_cube_image(combined, obs_date, show=False)                             # plotting resampled exposure (combined dithers if any) onto cube grid (more noisy)
        plot_coadded_spectrum(combined, flux_1d, sigma_1d, obs_date, show=False,    # quick-look 1D spectrum which is a co-add of fibers indicated in IFU diagnostic plot
                              bunit=(r'erg/s/cm$^2$/$\AA$' if throughput_file else 'counts / s'), extract_info=extract_info,
                              mask=wl_bits)
    flux_1d[(wl_bits & MASK_DONOTUSE) != 0] = np.nan

    ssc_file = combined['exp']['ssc']['file']
    out_dir = processed_data_dir / obs_date
    out_dir.mkdir(parents=True, exist_ok=True)
    out_2d = out_dir / f'{obs_date}.reduced.postproc.fits'
    out_1d = out_dir / f'{obs_date}.reduced.postproc_1Dspec.fits'

    # 2D product (row-stacked spectra + cube)
    write_postprocessed_fits(combined, str(out_2d), throughput_file=throughput_file)

    keep = clip_edges_mask(combined['wave'])
    # good detector pixels summed over the co-added fibers of all exposures
    gpcnt_1d = np.sum(combined['gpcnt_all'][inside], axis=0)[keep] if combined.get('gpcnt_all') is not None else None
    write_1d_fits(template_file=ssc_file, wave=combined['wave'][keep],
                  flux=flux_1d[keep], sigma=sigma_1d[keep],
                  out_file=str(out_1d), throughput_file=throughput_file, mask=wl_bits[keep], gpcnt=gpcnt_1d)

    print(f'\n\nwrote {out_2d}')
    print(f'wrote {out_1d}', end='\n\n')


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('obs_date', help='YYYYMMDD of the science observation to postprocess')

    p.add_argument('--telluric-standard-date', default=None,
                    help='YYYYMMDD a telluric-standard star was observed on (same night as obs_date if equal to it). Omit to fit the science target\'s own spectrum instead.')
    p.add_argument('--telluric-standard-polyorder', type=int, default=8,
                    help='Continuum polynomial order for the star-model telluric fit.')
    p.add_argument('--target-polyorder', type=int, default=4,
                    help='Continuum polynomial order for the poly-model telluric fit, used when no telluric standard is given.')

    p.add_argument('--specphot-date', default=None,
                    help='YYYYMMDD of a spec-phot standard observation. If omitted, flux calibration and dither combination are both skipped.')
    p.add_argument('--specphot-polyorder', type=int, default=10,
                    help='Continuum polynomial order for the spec-phot standard\'s self telluric correction with star-model.')

    p.add_argument('--no-dithers', action='store_true',
                    help='Use only the first exposure instead of combining all dithered exposures. A single-exposure cube is still built and written as the usual combined outputs (cube + 1D + plots).')

    p.add_argument('--n-coadd-fibers', type=int, default=None,
                    help='Co-add this many brightest fibers per exposure for the 1D spectrum. Omit to co-add fibers with median SNR > 3.')

    p.add_argument('--plot-reduced-spectra', action='store_true',
                    help='Diagnostic plots of the raw, continuum fit, and reduced spectra from the previous reduction step for every fiber in the observation.')

    return p.parse_args()


def main():
    args = parse_args()
    log_path = processed_data_dir / args.obs_date / f'postprocessing_{datetime.now():%Y%m%d_%H%M%S}.log'
    with tee_stdout_to_log(log_path):
        run(args)


def run(args):
    if args.plot_reduced_spectra:
        plot_reduced_1D_spectra(args.obs_date)

    exposures = get_reduced_exposures(args.obs_date)

    target_name, sci_exposures, extra_name, _ = identify_target_and_standard(exposures)
    if extra_name is not None and args.telluric_standard_date and args.telluric_standard_date != args.obs_date:
        raise ValueError(
            f'Found two objects on {args.obs_date} ({target_name}, {extra_name}) but '
            f'--telluric-standard-date does not match obs_date -- pass '
            f'--telluric-standard-date {args.obs_date} if {extra_name} is a telluric standard '
            'observed the same night, otherwise check the data.'
        )

    n_dithers = len(sci_exposures)
    print(f'\n\nscience target: {target_name}\nfound {n_dithers} exposure(s) on {args.obs_date}'
          + (' (dithered)' if n_dithers > 1 else ''), end='\n\n')

    if args.no_dithers and n_dithers > 1:
        print(f'--no-dithers is set -- using the first of {n_dithers} exposures only '
              '(still cubed and written as combined outputs).')
        sci_exposures = sci_exposures[:1]

    telluric_fit = resolve_telluric_correction(args, exposures, target_name, sci_exposures)
    throughput_file, specphot = get_throughput_file(sci_exposures, args)
    # Spec-phot standard from another night: response shape from the same-night telluric standard
    if throughput_file is not None and args.specphot_date != args.obs_date and args.telluric_standard_date == args.obs_date:
        print(f'\n\nFlux calibration: {extra_name} response shape scaled to the spec-phot throughput level', end='\n\n')
        throughput_file = same_night_throughput(telluric_fit, extra_name, specphot, throughput_file, args.obs_date,
                                                sci_exposures[0]['grating_angle'])

    per_exposure_results = [
        process_single_exposure(exp, exposures, telluric_fit, throughput_file=throughput_file, obs_date=args.obs_date)
        for exp in sci_exposures
    ]

    combined = combine_dithers(per_exposure_results)
    write_combined_outputs(combined, args.obs_date, throughput_file, n_coadd_fibers=args.n_coadd_fibers)


if __name__ == '__main__':
    main()
