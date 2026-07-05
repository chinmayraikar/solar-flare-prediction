from astropy.io import fits

path = r'C:\isro_hackathon\AL1_SLX_L1_20260616_v1.0\SDD2\AL1_SOLEXS_20260616_SDD2_L1.lc.gz'

with fits.open(path) as hdul:
    header = hdul[1].header
    print("Full header:")
    print(repr(header))