"""
veo_geometry.py — modelo físico de la cámara VEO.

El frame que ve el pipeline (tras ``pipeline_core.preprocess_half``) es una imagen pinhole exacta: la descompresión
elástica y la distorsión ya están deshechas, y el recorte + reescalado solo cambia K. Además las dos lentes están
montadas en el mismo cuerpo, con un giro relativo conocido (matrices del visor de VEO). Por tanto las DOS homografías
de un campo dependen de una única pose de cámara (3 giros + 3 posición) en vez de 2 x 8 parámetros sueltos.

Ejes de campo: x 0..L (a lo largo), y 0..W (y crece HACIA la cámara), z hacia arriba.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares

import pipeline_core as core
from veo_pipeline import DIST_COEFFS, K_LEFT, K_RIGHT, LENS_LEFT2CAMERA, LENS_RIGHT2CAMERA

W_PX, H_PX = 2048, 1024


def effective_K(cam):
    """K pinhole de la imagen preprocesada de cada cámara ('A' o 'B')."""
    K = K_LEFT if cam == 'A' else K_RIGHT
    nk, (x, y, rw, rh) = cv2.getOptimalNewCameraMatrix(K, DIST_COEFFS, (W_PX, H_PX), alpha=core.ALPHA_UNDIST)
    sx, sy = W_PX / rw, H_PX / rh
    # cv2.resize alinea centros de píxel: u' = (u - x + .5) * s - .5
    S = np.array([[sx, 0, (0.5 - x) * sx - 0.5], [0, sy, (0.5 - y) * sy - 0.5], [0, 0, 1.0]])
    return S @ nk


K_EFF = {c: effective_K(c) for c in 'AB'}
# giro lente -> cuerpo (ejes: x derecha, y abajo, z al frente) y posición de la lente en el cuerpo (m)
R_LENS = {'A': LENS_LEFT2CAMERA[:3, :3], 'B': LENS_RIGHT2CAMERA[:3, :3]}
T_LENS = {'A': LENS_LEFT2CAMERA[:3, 3], 'B': LENS_RIGHT2CAMERA[:3, 3]}


def _orth(R):
    u, _, v = np.linalg.svd(R)
    return u @ v


R_LENS = {c: _orth(R) for c, R in R_LENS.items()}
# cuerpo mirando de frente al campo desde la banda y=W: derecha=+x, abajo=-z, frente=-y
R0 = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, -1.0, 0]])     # columnas = ejes del cuerpo en el campo


def projection(pose, cam, df=1.0):
    """pose = (rx, ry, rz [rad, giro del cuerpo], cx, cy, cz [m]) -> matriz 3x4 campo -> píxel."""
    Rb = R0 @ cv2.Rodrigues(np.asarray(pose[:3], float))[0]
    c = np.asarray(pose[3:6], float) + Rb @ T_LENS[cam]
    R = (Rb @ R_LENS[cam]).T
    K = K_EFF[cam].copy()
    K[0, 0] *= df; K[1, 1] *= df
    return K @ np.c_[R, -R @ c]


def homography(pose, cam, df=1.0):
    """Homografía píxel -> metros (misma convención que los .npy)."""
    H = np.linalg.inv(projection(pose, cam, df)[:, [0, 1, 3]])
    return H / H[2, 2]


def project(P, xyz):
    xyz = np.atleast_2d(np.asarray(xyz, float))
    if xyz.shape[1] == 2:
        xyz = np.c_[xyz, np.zeros(len(xyz))]
    q = P @ np.c_[xyz, np.ones(len(xyz))].T
    uv = (q[:2] / q[2]).T
    uv[q[2] <= 0.1] = np.nan
    return uv


def fit_pose(pairs, L, W, free_f=False, x0=None):
    """pairs: {'A': (px Nx2, m Nx2), 'B': ...}. Minimiza el error EN PÍXELES. Devuelve (pose, df, rms_px, residuos)."""
    def res(p):
        df = p[6] if free_f else 1.0
        out = []
        for c, (px, m) in pairs.items():
            r = project(projection(p, c, df), m) - px
            out.append(np.nan_to_num(r, nan=500.0).ravel())
        return np.concatenate(out)
    best = None
    for h in ([None] if x0 is not None else [4, 8, 14]):
        for back in ([None] if x0 is not None else [4, 15]):
            s = np.asarray(x0, float) if x0 is not None else np.array([0, 0, 0, L / 2, W + back, h], float)
            if free_f:
                s = np.r_[s[:6], 1.0]
            r = least_squares(res, s, loss='soft_l1', f_scale=5.0, x_scale=np.r_[[.05] * 3, [3.] * 3, [.02] * free_f])
            if best is None or r.cost < best.cost:
                best = r
    rr = res(best.x)
    return best.x[:6], (best.x[6] if free_f else 1.0), float(np.sqrt((rr ** 2).mean() * 2)), rr
