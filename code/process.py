"""Offline EKF replay, independent endpoint evaluation, and plots."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ekf import EKF, motion, rot, wrap


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def load_events(path):
    with open(path) as f:
        rows = list(csv.DictReader(f))
    rows = sorted(rows, key=lambda r: float(r['t']))
    return rows


def aligned_events(rows, cfg):
    """Interpolate received odometry to each event. Not a state smoother.
    Position and attitude use independent timestamp streams; angles unwrapped.
    """
    def stream(kind, n):
        a = np.array([[float(r['t'])]+[float(r[k]) for k in ['a','b','c'][:n]]
                      for r in rows if r['kind'] == kind])
        if a.ndim != 2 or len(a) < 2:
            raise ValueError('Need at least two samples of '+kind)
        # Stable sort then keep last of duplicate timestamp entries.
        a = a[np.argsort(a[:, 0], kind='stable')]
        return a[np.r_[np.diff(a[:, 0]) > 0, True]]
    p, a = stream('pos', 2), stream('yaw', 1)
    a[:, 1] = np.unwrap(np.deg2rad(a[:, 1])*cfg['sdk_yaw_sign'])
    p[:, 2] *= cfg['sdk_y_sign']
    lo, hi = max(p[0, 0], a[0, 0]), min(p[-1, 0], a[-1, 0])
    if hi <= lo:
        raise ValueError('No overlapping odometry streams')
    for data in (p, a):
        relevant = data[(data[:, 0] >= lo-cfg['max_odom_gap_s']) &
                        (data[:, 0] <= hi+cfg['max_odom_gap_s'])]
        if len(relevant) < 2 or np.max(np.diff(relevant[:, 0])) > cfg['max_odom_gap_s']:
            raise ValueError('Odometry gap too large: inspect connection before accepting trial')
    # Camera acquisition latency is not supplied by SDK; configurable offset.
    bs = [(float(r['t'])+cfg.get('bearing_time_offset_s', 0), float(r['a']))
          for r in rows if r['kind'] == 'bearing']
    bs = [(t,z) for t,z in bs if lo <= t <= hi]
    times = sorted(set([lo, hi]+list(p[(p[:,0]>lo)&(p[:,0]<hi),0])+[t for t,_ in bs]))
    bearings = {}
    for t,z in bs:
        bearings.setdefault(t, []).append(z)
    def pose(t):
        return np.array([np.interp(t,p[:,0],p[:,1]),
                         np.interp(t,p[:,0],p[:,2]), np.interp(t,a[:,0],a[:,1])])
    base = pose(lo)
    initial = np.array(cfg['initial_pose'])
    # Assumes SDK position axes remain fixed in its session/world frame.
    R0 = rot(initial[2]-base[2])
    for t in times:
        raw = pose(t)
        world = np.r_[initial[:2]+R0@(raw[:2]-base[:2]),
                      initial[2]+raw[2]-base[2]]
        yield t, world, bearings.get(t, [])


def replay(raw_path, cfg, out, propagate=True):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = load_events(raw_path)
    if any(r['kind'] == 'abort' for r in raw):
        raise ValueError('Aborted trial: retain raw data, but repeat the experimental trial')
    events = list(aligned_events(raw, cfg))
    f = EKF(cfg)
    odom = np.array(cfg['initial_pose'], float)
    trajectory, gains = [], []
    last_t, last_pose = events[0][0], events[0][1]
    for t, odom_pose, bearings in events:
        dt = t-last_t
        u = np.r_[rot(-last_pose[2])@(odom_pose[:2]-last_pose[:2]),
                  float(wrap(odom_pose[2]-last_pose[2]))]
        if dt > 0:
            f.predict(u, dt, propagate)
            odom = motion(odom, u)
        for z in bearings:
            innovation, S, K, nis, accepted = f.correct(z)
            gains.append(dict(reading=len(gains)+1, t=t, bearing=z,
                              innovation=innovation, S=S, K_x=K[0], K_y=K[1],
                              K_theta=K[2], nis=nis, accepted=int(accepted)))
        trajectory.append(dict(t=t, odom_x=odom[0], odom_y=odom[1], odom_theta=odom[2],
                               ekf_x=f.x[0], ekf_y=f.x[1], ekf_theta=f.x[2],
                               sigma_x=np.sqrt(f.P[0,0]), sigma_y=np.sqrt(f.P[1,1]),
                               sigma_theta=np.sqrt(f.P[2,2])))
        last_t, last_pose = t, odom_pose
    write_csv(out/'trajectory.csv', trajectory)
    write_csv(out/'gains.csv', gains)
    (out/'config_used.json').write_text(json.dumps(cfg, indent=2))
    (out/'final_covariance.json').write_text(json.dumps(f.P.tolist(), indent=2))
    fig, ax = plt.subplots()
    ax.plot([r['odom_x'] for r in trajectory], [r['odom_y'] for r in trajectory], label='Odometry')
    ax.plot([r['ekf_x'] for r in trajectory], [r['ekf_y'] for r in trajectory], label='EKF')
    ax.scatter(*cfg['tag_xy'], marker='*', s=100, label='Fixed tag')
    ax.scatter(*cfg['initial_pose'][:2], marker='o', label='Known start')
    ax.set(xlabel='x (m)', ylabel='y (m)', title=Path(raw_path).stem)
    ax.axis('equal'); ax.grid(); ax.legend()
    fig.savefig(out/'trajectory.png', dpi=180, bbox_inches='tight'); plt.close(fig)
    print(f'{raw_path}: {len(gains)} bearings, {sum(g["accepted"] for g in gains)} accepted; output {out}')
    if not gains:
        print('WARNING: no bearing correction; this is not a valid camera/EKF trial.')
    return trajectory, gains


def summarize(root, truth_path, out):
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    with open(truth_path) as f:
        truth = list(csv.DictReader(f))
    results = []
    fig, ax = plt.subplots()
    seen = set()
    for g in truth:
        trial = g['trial']
        if trial in seen:
            raise ValueError('Duplicate trial '+trial)
        seen.add(trial)
        tx, ty = float(g['actual_x']), float(g['actual_y'])
        with (root/trial/'trajectory.csv').open() as f:
            tr = list(csv.DictReader(f))
        e = {k: float(v) for k,v in tr[-1].items()}
        dx, dy = e['ekf_x']-tx, e['ekf_y']-ty
        results.append(dict(trial=trial, actual_x=tx, actual_y=ty,
            odom_x=e['odom_x'], odom_y=e['odom_y'], ekf_x=e['ekf_x'], ekf_y=e['ekf_y'],
            odom_error_m=np.hypot(e['odom_x']-tx,e['odom_y']-ty),
            ekf_error_m=np.hypot(dx,dy), ekf_dx=dx, ekf_dy=dy,
            sigma_x=e['sigma_x'], sigma_y=e['sigma_y'],
            x_error_over_sigma=dx/e['sigma_x'], y_error_over_sigma=dy/e['sigma_y'],
            x_within_1sigma=int(abs(dx)<=e['sigma_x']), y_within_1sigma=int(abs(dy)<=e['sigma_y'])))
        ax.plot([float(r['odom_x']) for r in tr],[float(r['odom_y']) for r in tr],
                '--', alpha=.5, label='Odometry' if len(results)==1 else None)
        ax.plot([float(r['ekf_x']) for r in tr],[float(r['ekf_y']) for r in tr],
                alpha=.7, label='EKF' if len(results)==1 else None)
        ax.scatter(tx,ty,c='black',s=20,label='Measured endpoints' if len(results)==1 else None)
    if not results:
        raise ValueError('No measured trials in ground truth file')
    write_csv(out/'results_table.csv',results)
    stats = dict(trials=len(results),
        mean_odom_error_m=float(np.mean([r['odom_error_m'] for r in results])),
        mean_ekf_error_m=float(np.mean([r['ekf_error_m'] for r in results])),
        x_1sigma_fraction=float(np.mean([r['x_within_1sigma'] for r in results])),
        y_1sigma_fraction=float(np.mean([r['y_within_1sigma'] for r in results])))
    (out/'summary.json').write_text(json.dumps(stats,indent=2))
    ax.set(xlabel='x (m)',ylabel='y (m)',title='Repeated-trial trajectories')
    ax.axis('equal'); ax.grid(); ax.legend()
    fig.savefig(out/'all_trajectories.png',dpi=180,bbox_inches='tight'); plt.close(fig)
    print(json.dumps(stats,indent=2))
    if not 8 <= len(results) <= 10:
        print('Assignment requires 8–10 real trials.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sp=p.add_subparsers(dest='cmd',required=True)
    for name in ['replay','compare']:
        q=sp.add_parser(name)
        q.add_argument('raw'); q.add_argument('--config',default='config.json')
        q.add_argument('--out',required=True)
    q=sp.add_parser('summarize')
    q.add_argument('--root',default='results'); q.add_argument('--truth',default='ground_truth.csv')
    q.add_argument('--out',default='summary')
    args=p.parse_args()
    if args.cmd=='summarize':
        summarize(args.root,args.truth,args.out); return
    cfg=json.loads(Path(args.config).read_text())
    if args.cmd=='replay':
        replay(args.raw,cfg,args.out); return
    # Identical raw data, initial state, Q, R; only propagation switch differs.
    _,a=replay(args.raw,cfg,Path(args.out)/'full',True)
    _,b=replay(args.raw,cfg,Path(args.out)/'no_propagation',False)
    fig,ax=plt.subplots()
    for gs,label in [(a,'Full EKF'),(b,'Omitted covariance propagation')]:
        ax.plot([g['reading'] for g in gs],[g['K_y'] for g in gs],label=label)
    ax.set(xlabel='Bearing reading number',ylabel='K_y (m/rad)',title='Same recorded trial')
    ax.grid(); ax.legend()
    fig.savefig(Path(args.out)/'gain_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)

if __name__=='__main__':
    main()
