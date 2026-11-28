"""Bearing-only planar EKF. SI units; x forward, y left, yaw CCW."""
import numpy as np


def wrap(a):
    return (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi


def rot(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s], [s, c]])


def motion(x, u):
    """u = body-frame [forward increment, left increment, CCW yaw increment]."""
    y = np.array(x, float).copy()
    y[:2] += rot(x[2]) @ u[:2]
    y[2] = wrap(x[2] + u[2])
    return y


def motion_jacobians(x, u):
    c, s = np.cos(x[2]), np.sin(x[2])
    F = np.eye(3)
    F[0, 2] = -s*u[0] - c*u[1]
    F[1, 2] = c*u[0] - s*u[1]
    G = np.eye(3)
    G[:2, :2] = rot(x[2])
    return F, G


def bearing_model(x, tag, camera):
    """camera = [forward offset m, left offset m, fixed yaw rad].
    Assumes camera is level, with fixed extrinsics relative to chassis.
    """
    offset = rot(x[2]) @ np.asarray(camera[:2])
    dx, dy = np.asarray(tag) - (x[:2] + offset)
    r2 = dx*dx + dy*dy
    if r2 < 1e-8:
        raise ValueError('Tag too close to camera for a bearing measurement')
    # d(camera_position)/d(theta) = [-offset_y, offset_x]
    H = np.array([[dy/r2, -dx/r2,
                   -(dx*offset[0]+dy*offset[1])/r2 - 1.]])
    h = float(wrap(np.arctan2(dy, dx) - x[2] - camera[2]))
    return h, H


class EKF:
    def __init__(self, config):
        self.x = np.array(config['initial_pose'], float)
        self.P = np.diag(np.array(config['initial_std'], float)**2)
        self.cfg = config

    def predict(self, u, dt, propagate=True):
        F, G = motion_jacobians(self.x, u)
        # Continuous random-walk variance rates in body coordinates.
        Q = np.diag(self.cfg['q_rate']) * dt
        self.x = motion(self.x, u)
        if propagate:
            self.P = F @ self.P @ F.T + G @ Q @ G.T
        self.P = (self.P + self.P.T)/2

    def correct(self, z):
        h, H = bearing_model(self.x, self.cfg['tag_xy'], self.cfg['camera'])
        R = self.cfg['bearing_std_rad']**2
        innovation = float(wrap(z-h))
        S = float((H @ self.P @ H.T).item() + R)
        K = self.P @ H.T / S
        nis = innovation**2 / S
        # Optional 1D normalized innovation gate; null disables it.
        gate = self.cfg.get('nis_gate')
        accepted = gate is None or nis <= gate
        if accepted:
            self.x += K[:, 0]*innovation
            self.x[2] = wrap(self.x[2])
            A = np.eye(3)-K@H
            # Joseph form is algebraically equivalent to (I-KH)P for optimal K.
            self.P = A @ self.P @ A.T + (K @ K.T)*R
            self.P = (self.P+self.P.T)/2
        return innovation, S, K[:, 0], nis, accepted
