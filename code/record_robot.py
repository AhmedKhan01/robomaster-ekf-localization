"""Record raw odometry and calibrated tag bearings; optional straight motion.
Default is stationary. Robot control requires --drive.
"""
import argparse
import csv
import json
import threading
import time
from pathlib import Path
import cv2
import numpy as np


def marker_bearing(frame, detector, target_id, K, dist):
    corners, ids, _ = detector.detectMarkers(frame)
    if ids is None:
        return None
    cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    for cs, ident in zip(corners, ids.ravel()):
        if int(ident) != target_id:
            continue
        # Undistort each corner, then project marker-plane centre. The arithmetic
        # mean of the pixel corners is not the perspective image of its centre.
        und = cv2.undistortPoints(cs.reshape(4,1,2), K, dist).reshape(4,2)
        square = np.float32([[0,0],[1,0],[1,1],[0,1]])
        H = cv2.getPerspectiveTransform(square, und.astype(np.float32))
        centre = H @ np.array([.5,.5,1.])
        xn = centre[0]/centre[2]
        # Image right is negative bearing in x-forward/y-left coordinates.
        return float(-np.arctan(xn))
    return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trial',required=True)
    p.add_argument('--root',default='data')
    p.add_argument('--calibration',default='camera.npz')
    p.add_argument('--conn',choices=['ap','sta','rndis'],default='ap')
    p.add_argument('--tag-id',type=int,default=0)
    p.add_argument('--duration',type=float,default=10.)
    p.add_argument('--speed',type=float,default=.2)
    p.add_argument('--drive',action='store_true')
    p.add_argument('--video',action='store_true')
    a=p.parse_args()
    if not 0 < a.duration <= 60 or not 0 < a.speed <= .3:
        p.error('Use duration in (0,60] s and speed in (0,0.3] m/s')
    from robomaster import robot, camera
    cal=np.load(a.calibration)
    K,dist=cal['K'],cal['dist']
    expected=tuple(cal['image_size'].astype(int))
    out=Path(a.root); out.mkdir(parents=True,exist_ok=True)
    path=out/(a.trial+'.csv')
    # Refuse overwriting an existing experimental trial.
    f=path.open('x',newline='')
    writer=csv.writer(f); writer.writerow(['t','kind','a','b','c'])
    lock=threading.Lock()
    origin=time.monotonic()
    latest={'pos':-1.,'yaw':-1.}
    def log(kind,values,t=None):
        t=time.monotonic()-origin if t is None else t
        vals=list(values)
        with lock:
            writer.writerow([t,kind]+vals+['']*(3-len(vals)))
            f.flush()
            if kind in latest:
                latest[kind]=t
    def pos(data): log('pos',data[:2])
    def yaw(data): log('yaw',[data[0]])
    detector=cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11),cv2.aruco.DetectorParameters())
    ep=robot.Robot(); video=None; stream=False; initialized=False
    try:
        ep.initialize(conn_type=a.conn); initialized=True
        ep.chassis.drive_speed(x=0,y=0,z=0)
        ep.chassis.sub_position(cs=1,freq=20,callback=pos)
        ep.chassis.sub_attitude(freq=20,callback=yaw)
        ep.camera.start_video_stream(display=False,resolution=camera.STREAM_720P); stream=True
        start=time.monotonic()
        last_b=-1.
        while True:
            now=time.monotonic()
            elapsed=now-start
            # Two stationary seconds before/after timed motion; same every trial.
            if elapsed > a.duration+4:
                break
            moving=a.drive and 2 <= elapsed < 2+a.duration
            if moving:
                if min(latest.values()) < 0 or now-origin-min(latest.values()) > .3:
                    raise RuntimeError('Odometry stale; robot stopped. Discard incomplete trial.')
                # Built-in timeout stops robot if the camera/read loop blocks.
                ep.chassis.drive_speed(x=a.speed,y=0,z=0,timeout=.5)
            else:
                ep.chassis.drive_speed(x=0,y=0,z=0,timeout=.5)
            before=time.monotonic()
            frame=ep.camera.read_cv2_image(strategy='newest',timeout=.3)
            stamp=(before+time.monotonic())/2-origin
            if frame is None:
                continue
            if tuple(frame.shape[1::-1]) != expected:
                raise ValueError('Calibration/stream resolutions differ; recalibrate at this resolution')
            z=marker_bearing(frame,detector,a.tag_id,K,dist)
            if z is not None and stamp-last_b >= .2:
                log('bearing',[z],stamp); last_b=stamp
            if a.video:
                if video is None:
                    video=cv2.VideoWriter(str(out/(a.trial+'.avi')),cv2.VideoWriter_fourcc(*'MJPG'),20,expected)
                    if not video.isOpened():
                        raise RuntimeError('Video writer failed')
                video.write(frame)
                log('frame',[0],stamp)
            cv2.putText(frame,('MOVING' if moving else 'STATIONARY')+' | q: stop',
                        (15,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(0,0,255),2)
            cv2.imshow('RoboMaster trial',frame)
            if cv2.waitKey(1)&255 == ord('q'):
                log('abort',[1]); break
        log('end',[1])
    except BaseException:
        log('abort',[1])
        raise
    finally:
        # Attempt each cleanup separately so a camera error cannot skip stopping.
        if initialized:
            for action in [lambda:ep.chassis.drive_speed(x=0,y=0,z=0),
                           lambda:ep.chassis.unsub_position(),lambda:ep.chassis.unsub_attitude(),
                           lambda:ep.camera.stop_video_stream() if stream else None,ep.close]:
                try: action()
                except Exception as err: print('Cleanup:',err)
        if video is not None: video.release()
        f.close(); cv2.destroyAllWindows()
        (out/(a.trial+'_recording.json')).write_text(json.dumps(vars(a),indent=2))
        print('Saved',path)

if __name__=='__main__': main()
