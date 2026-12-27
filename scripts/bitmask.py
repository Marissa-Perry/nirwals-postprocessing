# thresholds for the positional flags
TELL_MIN = 0.60      # TELLURIC below this transmission
SKY_NSIG = 50.0      # SKYLINE where sky > median + SKY_NSIG * MAD
N_FWHM = 0.5         # this many line FWHM(s) are flagged on each side of a skyline
BADPIX_NSIG = 50.0   # BADPIX where |flux - running median| > BADPIX_NSIG * MAD (single pixels, --clip-badpix)
BADPIX_WIN = 50      # running median width [pixels]

MASKBITS = {
    'BADPIX':      (1, f'no valid extraction (reduced MASK) or isolated outlier pixel (> {BADPIX_NSIG:g} sigma, --clip-badpix)'),
    'SKYLINE':     (2, f'strong OH sky line (sky > {SKY_NSIG:g} sigma, +{N_FWHM:g} FWHM each side)'),
    'TELLURIC': (4, f'telluric transmission < {TELL_MIN:g}'),
    'DONOTUSE':    (8, 'do not use for analysis (= BADPIX, SKYLINE or TELLURIC)'),
}

# get bit values
MASK_BADPIX = MASKBITS['BADPIX'][0]
MASK_SKYLINE = MASKBITS['SKYLINE'][0]
MASK_LOWTELL = MASKBITS['TELLURIC'][0]
MASK_DONOTUSE = MASKBITS['DONOTUSE'][0]

# bits that DONOTUSE is built from
DONOTUSE_BITS = MASK_BADPIX | MASK_SKYLINE | MASK_LOWTELL


def write_maskbits_header(header):
    """
    Stamp MASKBIT<n> cards onto a FITS header so the MASK HDU self-describes.
    """
    for label, (value, desc) in MASKBITS.items():
        bit = value.bit_length() - 1            # 1->0, 2->1, 4->2, 8->3
        header[f'MASKBIT{bit}'] = (label, f'value {value}: {desc}')
    return header