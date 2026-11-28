"""Mathematical checks independent of robot hardware."""
import json
import unittest
from pathlib import Path
import numpy as np
from ekf import EKF, motion, motion_jacobians, bearing_model, wrap

class Checks(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads(Path(__file__).with_name('config.json').read_text())
    def test_jacobians(self):
        rng=np.random.default_rng(33)
        for _ in range(30):
            x=rng.normal(size=3); u=rng.normal(0,.1,3)
            F,G=motion_jacobians(x,u)
            eps=1e-6; eye=np.eye(3)*eps
            numF=np.column_stack([(motion(x+d,u)-motion(x-d,u))/(2*eps) for d in eye])
            numG=np.column_stack([(motion(x,u+d)-motion(x,u-d))/(2*eps) for d in eye])
            np.testing.assert_allclose(F,numF,atol=1e-8)
            np.testing.assert_allclose(G,numG,atol=1e-8)
            tag=np.array([4.,3.]); camera=[.15,-.04,.2]
            _,H=bearing_model(x,tag,camera)
            numH=np.array([float(wrap(bearing_model(x+d,tag,camera)[0]-bearing_model(x-d,tag,camera)[0]))/(2*eps) for d in eye])
            np.testing.assert_allclose(H[0],numH,atol=1e-8)
    def test_covariance_equivalence(self):
        f=EKF(self.cfg); f.predict(np.array([.1,.02,.01]),.05)
        P=f.P.copy(); _,H=bearing_model(f.x,self.cfg['tag_xy'],self.cfg['camera'])
        _,_,K,_,ok=f.correct(.3)
        self.assertTrue(ok)
        np.testing.assert_allclose(f.P,(np.eye(3)-K[:,None]@H)@P,atol=1e-14)
        self.assertGreaterEqual(np.linalg.eigvalsh(f.P).min(),-1e-14)
    def test_wrap_and_no_propagation(self):
        self.assertAlmostEqual(float(wrap(np.deg2rad(-358))),np.deg2rad(2))
        f=EKF(self.cfg); P=f.P.copy(); x=f.x.copy()
        f.predict(np.array([.1,0,0]),.05,False)
        np.testing.assert_equal(f.P,P)
        self.assertGreater(f.x[0],x[0])
    def test_covariance_remains_positive(self):
        f=EKF(self.cfg)
        for _ in range(200):
            f.predict(np.array([.002,0,.0001]),.05)
            z,_=bearing_model(f.x,self.cfg['tag_xy'],self.cfg['camera'])
            f.correct(z+.001)
            np.testing.assert_allclose(f.P,f.P.T,atol=1e-14)
            self.assertGreater(np.linalg.eigvalsh(f.P).min(),0)

if __name__=='__main__': unittest.main()
