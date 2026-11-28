"""Estimate stationary bearing scatter R from a separate stationary recording."""
import argparse
import numpy as np
from process import load_events
from ekf import wrap
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('raw')
a=p.parse_args()
z=np.array([float(r['a']) for r in load_events(a.raw) if r['kind']=='bearing'])
if len(z)<20: raise SystemExit('Need >=20 stationary bearing samples')
mu=np.arctan2(np.mean(np.sin(z)),np.mean(np.cos(z)))
s=float(np.std(wrap(z-mu),ddof=1))
print('samples:',len(z),'mean bearing rad:',mu,'std rad:',s,'std deg:',np.rad2deg(s),'R rad^2:',s*s)
print('Repeat at several visible locations. This estimates random scatter only; calibrate bias separately.')
