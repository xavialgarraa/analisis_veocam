"""
fast_preprocess.py
==================
Preprocesado VEO en GPU (drop-in de ``pipeline_core.preprocess_half``).

Reproduce los mismos tres pasos que la versión OpenCV, en el mismo orden y con
redondeo a uint8 entre pasos, pero con ``torch.grid_sample`` en CUDA:

    1. descompresión elástica   (veo_pipeline._elastic_remap)
    2. undistort racional alpha=1 (mapas de pipeline_core)
    3. crop del ROI válido + resize al tamaño original

En CPU, ``cv2.remap`` consume ~40 % del tiempo total del pipeline.

Uso:
    import pipeline_core as core, fast_preprocess
    fast_preprocess.install(core)          # parchea core.preprocess_half
    fast_preprocess.uninstall(core)        # restaura la versión original
"""
import numpy as np
import torch
import torch.nn.functional as F

from veo_pipeline import _elastic_remap

_state = {}          # caché de mapas en GPU, por (h, w)
_orig = {}           # preprocess_half original


def _to_grid(map_x: np.ndarray, map_y: np.ndarray, dev) -> torch.Tensor:
    """Mapa de píxeles (convención cv2.remap) -> grid normalizado [-1, 1]."""
    h, w = map_x.shape
    gx = 2.0 * torch.from_numpy(map_x).float() / (w - 1) - 1.0
    gy = 2.0 * torch.from_numpy(map_y).float() / (h - 1) - 1.0
    return torch.stack([gx, gy], dim=-1).unsqueeze(0).to(dev)


def _build(core, h: int, w: int, dev):
    if not core._maps_initialized:
        core.init_undistort_maps(h, w)
    ex, ey = _elastic_remap(h, w)
    st = {'elastic': _to_grid(ex, ey, dev)}
    for cam, (m1, m2, roi) in {'left': (core._map1_a, core._map2_a, core._roi_a),
                               'right': (core._map1_b, core._map2_b, core._roi_b)}.items():
        st[cam] = (_to_grid(m1, m2, dev), tuple(int(v) for v in roi))
    _state[(h, w)] = st
    return st


@torch.no_grad()
def preprocess_half_gpu(core, half_bgr: np.ndarray, cam: str = 'left',
                        device: str = 'cuda') -> np.ndarray:
    h, w = half_bgr.shape[:2]
    st = _state.get((h, w)) or _build(core, h, w, device)
    grid_u, (x, y, rw, rh) = st[cam]

    t = torch.from_numpy(np.ascontiguousarray(half_bgr)).to(device, non_blocking=True)
    t = t.permute(2, 0, 1).unsqueeze(0).float()
    t = torch.round(F.grid_sample(t, st['elastic'], mode='bilinear',
                                  padding_mode='zeros', align_corners=True))
    t = torch.round(F.grid_sample(t, grid_u, mode='bilinear',
                                  padding_mode='zeros', align_corners=True))
    t = t[:, :, y:y + rh, x:x + rw]
    t = torch.round(F.interpolate(t, size=(h, w), mode='bilinear', align_corners=False))
    out = t.clamp_(0, 255).byte().squeeze(0).permute(1, 2, 0).contiguous()
    return out.cpu().numpy()


def install(core, device: str = 'cuda'):
    """Sustituye core.preprocess_half por la versión GPU."""
    if 'fn' in _orig:
        return
    _orig['fn'] = core.preprocess_half
    core.preprocess_half = lambda half, cam='left': preprocess_half_gpu(core, half, cam, device)


def uninstall(core):
    if 'fn' in _orig:
        core.preprocess_half = _orig.pop('fn')
