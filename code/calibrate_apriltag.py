#!/usr/bin/env python3
"""Calibrate a level RoboMaster camera using many views of AprilTag 36h11 ID 3.

Python 3.8+, numpy, opencv-contrib-python >=4.8; RoboMaster SDK for capture only.
No chassis or gimbal movement commands are issued. Move the printed tag by hand.

1) python calibrate_apriltag.py capture --local-ip 192.168.2.22
2) python calibrate_apriltag.py fit --tag-size 0.160
   Replace 0.160 with the measured OUTER BLACK SQUARE side in metres.

Use a flat, square, matte tag. Collect 30-50 sharp views with varied tilt,
position, and size covering image edges and centre. One tag supplies only four
corners per view, so this is less redundant than a checkerboard/AprilGrid.
A successful fit or small reprojection error does not establish bearing accuracy.
Check independent known bearings before collecting experimental trials.
Output camera.npz matches the Phase 4 recorder: K, dist, image_size.
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np


def make_detector():
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),
        params,
    )


def object_corners(side):
    # Starting corner/rotation in the tag plane is arbitrary but consistent.
    return np.float32([[0, 0, 0], [side, 0, 0],
                       [side, side, 0], [0, side, 0]])


def estimate(views, image_size, side):
    obj = object_corners(side)
    points = [np.asarray(v['corners'], np.float32).reshape(4, 1, 2)
              for v in views]
    # Fit k1, k2, p1, p2; hold k3=0 to limit sparse-target overfitting.
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        [obj.copy() for _ in points], points, tuple(image_size), None, None,
        flags=cv2.CALIB_FIX_K3,
        criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 150, 1e-9),
    )
    errors = []
    for measured, rv, tv in zip(points, rvecs, tvecs):
        projected, _ = cv2.projectPoints(obj, rv, tv, K, dist)
        errors.append(float(np.sqrt(np.mean(np.sum(
            (measured.reshape(-1, 2)-projected.reshape(-1, 2))**2, axis=1)))))
    return float(rms), K, dist, errors


def capture(args):
    from robomaster import robot, camera, config
    if args.local_ip:
        config.LOCAL_IP_STR = args.local_ip
    out = Path(args.images)
    out.mkdir(parents=True, exist_ok=False)
    detector = make_detector()
    metadata = dict(family='tag36h11', tag_id=args.tag_id, image_size=None,
                    stream='720p', timestamp_source='host_monotonic_receive',
                    views=[])
    ep = robot.Robot()
    started = False
    print('Connecting. No chassis/gimbal movement commands will be issued.', flush=True)
    try:
        ep.initialize(conn_type=args.conn)
        ep.camera.start_video_stream(display=False, resolution=camera.STREAM_720P)
        started = True
        print('Click preview: s saves a view; q finishes. Aim for 30-50 diverse views.', flush=True)
        while True:
            frame = ep.camera.read_cv2_image(strategy='newest', timeout=2)
            if frame is None:
                continue
            h, w = frame.shape[:2]
            if metadata['image_size'] is None:
                metadata['image_size'] = [w, h]
                print('Stream resolution:', w, 'x', h, flush=True)
            elif metadata['image_size'] != [w, h]:
                raise ValueError('Stream resolution changed during capture')
            corners, ids, _ = detector.detectMarkers(frame)
            target = None
            shown = frame.copy()
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(shown, corners, ids)
                matches = [i for i, ident in enumerate(ids.ravel())
                           if int(ident) == args.tag_id]
                if len(matches) == 1:
                    target = corners[matches[0]].reshape(4, 2)
            label = 'ID {}: {} | saved {} | s save, q finish'.format(
                args.tag_id, 'VISIBLE' if target is not None else 'NOT VISIBLE',
                len(metadata['views']))
            cv2.putText(shown, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX,
                        0.65, (0, 200, 0) if target is not None else (0, 0, 255), 2)
            cv2.imshow('AprilTag camera calibration', shown)
            key = cv2.waitKey(1) & 255
            if key == ord('q'):
                break
            if key != ord('s'):
                continue
            if target is None:
                print('Not saved: show one complete tag with ID', args.tag_id, flush=True)
                continue
            if np.min(np.linalg.norm(target-np.roll(target, 1, axis=0), axis=1)) < 35:
                print('Not saved: tag too small; move it closer.', flush=True)
                continue
            if (np.any(target[:, 0] < 5) or np.any(target[:, 0] > w-6)
                    or np.any(target[:, 1] < 5) or np.any(target[:, 1] > h-6)):
                print('Not saved: keep the complete tag away from the image boundary.', flush=True)
                continue
            if any(np.sqrt(np.mean((target-np.asarray(v['corners']))**2)) < 8
                   for v in metadata['views']):
                print('Not saved: nearly duplicate view. Change position, tilt or distance.', flush=True)
                continue
            filename = 'view_{:03d}.png'.format(len(metadata['views'])+1)
            if not cv2.imwrite(str(out/filename), frame):
                raise IOError('Cannot save calibration image')
            metadata['views'].append(dict(image=filename,
                                         receive_monotonic_s=time.monotonic(),
                                         corners=target.tolist()))
            (out/'views.json').write_text(json.dumps(metadata, indent=2))
            print('Saved', len(metadata['views']), flush=True)
    finally:
        if started:
            try:
                ep.camera.stop_video_stream()
            except Exception as err:
                print('Camera cleanup:', err)
        try:
            ep.close()
        finally:
            cv2.destroyAllWindows()
    print('Saved {} views in {}. Run fit next.'.format(len(metadata['views']), out))


def fit(args):
    if not 0 < args.tag_size < 2:
        raise ValueError('Enter the measured black-square side in METRES')
    output = Path(args.out)
    if output.exists():
        raise FileExistsError('Output exists; use a new --out filename to preserve it')
    manifest = Path(args.images)/'views.json'
    metadata = json.loads(manifest.read_text())
    views = metadata['views']
    if len(views) < 30:
        raise ValueError('Need at least 30 diverse usable views; capture more in a new session')
    rms, K, dist, errors = estimate(views, metadata['image_size'], args.tag_size)
    if not np.isfinite(K).all() or not np.isfinite(dist).all() or min(K[0, 0], K[1, 1]) <= 0:
        raise ValueError('Invalid calibration solution: improve view diversity')
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(str(output), K=K, dist=dist,
             image_size=np.array(metadata['image_size']), rms_px=rms,
             family='tag36h11', tag_id=metadata['tag_id'],
             tag_side_m=args.tag_size, views=len(views))
    report = dict(rms_px=rms, K=K.tolist(), dist=dist.tolist(),
                  image_size=metadata['image_size'], family='tag36h11',
                  tag_id=metadata['tag_id'], tag_side_m=args.tag_size,
                  views=len(views), per_view_rms_px=errors,
                  model='OpenCV pinhole: k1,k2,p1,p2 fitted; k3 fixed to zero',
                  limitations='Four corners per view. Check independent bearings; low reprojection RMS is insufficient validation.')
    output.with_suffix('.report.json').write_text(json.dumps(report, indent=2))
    print('Views:', len(views), '\nImage size:', metadata['image_size'])
    print('RMS reprojection error (pixels):', rms)
    print('K =\n', K, '\ndist =', dist.ravel())
    print('Saved:', output)
    print('Send the matrix, distortion and RMS for review before experimental runs.')


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    q = sub.add_parser('capture')
    q.add_argument('--local-ip')
    q.add_argument('--conn', choices=['ap', 'sta', 'rndis'], default='ap')
    q.add_argument('--tag-id', type=int, default=3)
    q.add_argument('--images', default='apriltag_calibration_views')
    q = sub.add_parser('fit')
    q.add_argument('--images', default='apriltag_calibration_views')
    q.add_argument('--tag-size', type=float, required=True)
    q.add_argument('--out', default='camera.npz')
    args = p.parse_args()
    if args.command == 'capture':
        capture(args)
    else:
        fit(args)


if __name__ == '__main__':
    main()
