from astropy.io import fits

path = r'C:\isro_hackathon\AL1_SLX_L1_20260616_v1.0\SDD2\AL1_SOLEXS_20260616_SDD2_L1.lc.gz'

hdul = fits.open(path)
hdul.info()
print('---')
print('Columns:', hdul[1].columns.names)
print('First 5 rows:')
for col in hdul[1].columns.names:
    print(f'  {col}: {hdul[1].data[col][:5]}')
hdul.close()