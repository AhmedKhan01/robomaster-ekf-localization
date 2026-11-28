"""Marker/checkerboard generation, RoboMaster calibration-image capture, calibration."""
import argparse
from pathlib import Path
import cv2
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='cmd',required=True)
    sub.add_parser('targets')
    q=sub.add_parser('capture'); q.add_argument('--conn',default='ap',choices=['ap','sta','rndis'])
    q.add_argument('--out',default='calibration_images')
    q=sub.add_parser('calibrate'); q.add_argument('--images',default='calibration_images')
    q.add_argument('--square',type=float,default=.025,help='Measured square side, metres')
    q.add_argument('--out',default='camera.npz')
    a=p.parse_args()
    if a.cmd=='targets':
        d=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        tag=cv2.aruco.generateImageMarker(d,0,600)
        cv2.imwrite('tag_0.png',cv2.copyMakeBorder(tag,100,100,100,100,cv2.BORDER_CONSTANT,value=255))
        # 10 by 7 squares => 9 by 6 INNER corners.
        board=np.full((900,1200),255,np.uint8)
        for y in range(7):
            for x in range(10):
                board[100+y*100:200+y*100,100+x*100:200+x*100]=255*((x+y)%2)
        cv2.imwrite('checkerboard_9x6.png',board)
        print('Print targets without stretching; measure checker square size.')
    elif a.cmd=='capture':
        from robomaster import robot,camera
        out=Path(a.out); out.mkdir(parents=True,exist_ok=True)
        ep=robot.Robot(); ep.initialize(conn_type=a.conn)
        try:
            ep.chassis.drive_speed(x=0,y=0,z=0)
            ep.camera.start_video_stream(display=False,resolution=camera.STREAM_720P)
            print('s: save a calibration view; q: finish. Keep robot stationary.')
            while True:
                frame=ep.camera.read_cv2_image(strategy='newest',timeout=1)
                if frame is None: continue
                cv2.imshow('Calibration capture',frame)
                key=cv2.waitKey(1)&255
                if key==ord('q'): break
                if key==ord('s'):
                    import time
                    path=out/(str(time.time_ns())+'.png')
                    cv2.imwrite(str(path),frame); print(path)
        finally:
            try: ep.camera.stop_video_stream()
            finally: ep.close(); cv2.destroyAllWindows()
    else:
        obj=np.zeros((9*6,3),np.float32)
        obj[:,:2]=np.mgrid[0:9,0:6].T.reshape(-1,2)*a.square
        objects,images=[],[]; size=None
        for path in sorted(Path(a.images).glob('*.png')):
            im=cv2.imread(str(path),cv2.IMREAD_GRAYSCALE)
            if im is None: continue
            this_size=im.shape[::-1]
            if size is not None and size!=this_size: raise ValueError('Mixed image sizes')
            size=this_size
            ok,corners=cv2.findChessboardCornersSB(im,(9,6))
            if ok:
                objects.append(obj.copy()); images.append(corners)
        if len(images)<15: raise ValueError('Capture at least 15 diverse detected checkerboard views')
        rms,K,dist,_,_=cv2.calibrateCamera(objects,images,size,None,None)
        np.savez(a.out,K=K,dist=dist,image_size=np.array(size),rms_px=rms)
        print('RMS reprojection error (pixels):',rms,'\nK=',K,'\nSaved',a.out)
        print('Inspect calibration quality; low RMS alone does not prove accuracy.')

if __name__=='__main__': main()
