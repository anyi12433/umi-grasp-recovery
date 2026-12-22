"""A synthetic internal view of a VT01 capsule, inspired by GelTip / GelSight.

The only changing input is *normal penetration*, in metres. No force,
object pose, slip speed, action or task label is used. Not calibrated to a
physical sensor. The same renderer works with archived and live taxels.
"""
from dataclasses import dataclass
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix


@dataclass(frozen=True)
class Optics:
    size: int = 224
    radius_mm: float = 12.8
    lens_offset_mm: float = 7.8
    sigma_mm: float = 0.82
    led_radius_mm: float = 11.5
    led_z_mm: float = -2.0
    contrast: float = 4.0  # fixed for every frame and condition
    specular: float = 0.18
    shininess: float = 18.0
    spread_mm: float = 1.7
    bulge_fraction: float = 0.65
    attenuation_per_mm: float = 4.4


def _unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-10)


def _dot(a, b):
    return np.einsum('...i,...i->...', a, b)


def _surface(length, cfg):
    """Equidistant image rays from the lens intersect a cylinder + hemisphere."""
    r, offset, n = cfg.radius_mm, cfg.lens_offset_mm, cfg.size
    v, u = np.indices((n, n), dtype=np.float64) - (n-1)/2
    rho = np.hypot(u, v)
    mask = rho <= (n/2-2)
    theta = np.arctan2(r, offset) * rho / (n/2-2)
    s, c = np.sin(theta), np.cos(theta)
    b = offset + length
    # Extend analytically by one pixel for derivatives at the shoulder.
    t = np.where(theta <= np.arctan2(r, b),
                 b*c + np.sqrt(np.maximum(r*r - (b*s)**2, 0)),
                 r / np.maximum(s, 1e-8))
    scale = t*s / np.maximum(rho, 1e-8)
    p = np.stack([scale*u, -scale*v, t*c-offset], axis=-1)
    outward = p.copy()
    outward[..., 2] = np.maximum(p[..., 2]-length, 0)
    return mask, p.astype('f'), _unit(outward).astype('f')


def _interpolator(xyz, points, length, cfg, sigma):
    """Local normalized Gaussian on the 3-D surface, accounting for ring density."""
    r = cfg.radius_mm
    radial = np.linalg.norm(xyz[:, :2], axis=1)
    z = xyz[:, 2]
    # Area per mesh vertex. The rings on the spherical tip crowd at the pole.
    width = np.where(z > length+1e-4, r*np.pi/32, 1.)
    width[np.isclose(z, length, atol=1e-4)] = (1.+r*np.pi/32)/2
    width[np.isclose(z, 0, atol=1e-4)] *= 0.5
    area = radial * (np.pi/32) * width
    area[radial < 1e-4] = 2*np.pi*r*r * (1-np.cos(np.pi/64))
    dist = cKDTree(points).sparse_distance_matrix(
        cKDTree(xyz), 4*sigma, output_type='coo_matrix')
    weights = np.exp(-0.5*(dist.data/sigma)**2) * area[dist.col]
    total = np.bincount(dist.row, weights, minlength=len(points))
    if np.any(total < 1e-9):
        raise ValueError('Taxels do not cover the VT01 surface at this bandwidth')
    return csr_matrix(((weights / total[dist.row]).astype('f'),
                       (dist.row, dist.col)), shape=dist.shape)


class TactileCamera:
    """Maps VT01 xyz_m (V,3) and depth_m (V,) to uint8 RGB. +X right, +Y up."""
    def __init__(self, xyz_m, optics=Optics()):
        self.cfg = cfg = optics
        xyz = np.asarray(xyz_m, dtype=np.float64)*1000
        if cfg.size < 64 or cfg.sigma_mm <= 0 or cfg.lens_offset_mm <= 0:
            raise ValueError('Invalid resolution, bandwidth or lens position')
        if xyz.ndim != 2 or xyz.shape[1] != 3 or not np.isfinite(xyz).all():
            raise ValueError('Expected finite sensor-frame coordinates [vertices,3]')
        self.length_mm = length = round(xyz[:, 2].max()-cfg.radius_mm)
        self.vertices = len(xyz)
        radial = np.hypot(xyz[:, 0], xyz[:, 1])
        radius = np.hypot(radial, np.maximum(xyz[:, 2]-length, 0))
        if (length not in (10,20) or not np.allclose(radius, cfg.radius_mm, atol=1e-3)
                or self.vertices != (length+16)*64+1 or xyz[:, 2].min() < -1e-4):
            raise ValueError('Expected the L10 or L20 VT01 mesh in the shoulder frame')
        self.mask, pos, out = _surface(length, cfg)
        self.pos = pos[self.mask]
        self.out = out[self.mask]
        self.weights = _interpolator(xyz, self.pos, length, cfg, cfg.sigma_mm)
        self.spread = _interpolator(xyz, xyz, length, cfg, cfg.spread_mm)
        # A separate 9DTact-inspired luminance proxy on the same curved skin.
        # A gentle radial falloff models a fixed, diffuse, uncalibrated backlight.
        self.gray_background = np.zeros(self.mask.shape, np.uint8)
        rho2 = sum((a-(cfg.size-1)/2)**2 for a in np.indices(self.mask.shape))
        self.gray_background[self.mask] = np.rint(
            170. - 18.*rho2[self.mask]/(cfg.size/2-2)**2).astype('uint8')
        # Analytical border continuation is only for the reference surface.
        self.pv, self.pu = [x[self.mask] for x in np.gradient(pos, axis=(0,1))]
        self.nv, self.nu = [x[self.mask] for x in np.gradient(out, axis=(0,1))]
        angles = np.deg2rad([150,30,270])
        self.leds = np.stack([cfg.led_radius_mm*np.cos(angles),
                              cfg.led_radius_mm*np.sin(angles),
                              np.full(3, cfg.led_z_mm)], axis=1).astype('f')
        self.lens = np.array([0,0,-cfg.lens_offset_mm], dtype='f')
        self.reference = self._shade(self.pos, _unit(np.cross(self.pu, self.pv)))
        # Ambient light, diffuse response and a fixed background exposure.
        self.base = 25. + 155.*self.reference
        self.background = np.zeros((*self.mask.shape, 3), np.uint8)
        self.background[self.mask] = np.rint(self.base).clip(0,255).astype('uint8')

    def _shade(self, p, inward):
        view = _unit(self.lens - p)
        light = _unit(self.leds[None,:,:] - p[:,None,:])
        ndotl = _dot(inward[:,None,:], light).clip(0,1)
        reflected = 2*ndotl[:,:,None]*inward[:,None,:]-light
        spec = _dot(reflected, view[:,None,:]).clip(0,1)**self.cfg.shininess
        return ndotl + self.cfg.specular * np.where(ndotl > 0, spec, 0)

    def _indentation(self, depth_m):
        """Normal indentation changes both tangent vectors and the reflected light."""
        d = np.asarray(depth_m, dtype='f')
        if d.shape != (self.vertices,) or not np.isfinite(d).all() or d.min() < 0:
            raise ValueError('Expected nonnegative finite taxel depths [vertices] in m')
        return (self.weights @ (1000*d)) if d.any() else None

    def render(self, depth_m):
        """GelTip-inspired RGB view only."""
        return self._rgb(self._indentation(depth_m))

    def render_pair(self, depth_m):
        """Return two alternative observations (RGB and mono), not two time points."""
        depth = self._indentation(depth_m)
        mono = self.gray_background.copy()
        if depth is not None:
            # Local compression and a broad, low-amplitude rim of displaced gel.
            # The two Gaussian kernels have unit row sums. No shear inference.
            wide = self.weights @ (self.spread @ (np.asarray(depth_m, dtype='f')*1000))
            delta = depth + self.cfg.bulge_fraction * (depth - wide)
            factor = np.exp(-self.cfg.attenuation_per_mm*delta)
            mono[self.mask] = np.rint(mono[self.mask]*factor).clip(0,255).astype('uint8')
        return self._rgb(depth), mono

    def _rgb(self, depth):
        if depth is None:
            return self.background.copy()
        h = np.zeros_like(self.mask, dtype='f')
        h[self.mask] = depth
        # Zero normal derivative at the shoulder. Never difference against black.
        dv, du = np.gradient(h)
        for axis, grad in enumerate((dv,du)):
            nxt, prev = np.roll(self.mask,-1,axis), np.roll(self.mask,1,axis)
            grad[~(nxt & prev)] = 0
        active = ((h > 0) | (du != 0) | (dv != 0)) & self.mask
        k = active[self.mask]
        height = h[active, None]
        out = self.out[k]
        # Derivatives of P' = P - h N, with h in mm and N outward.
        tu = self.pu[k] - du[active,None]*out - height*self.nu[k]
        tv = self.pv[k] - dv[active,None]*out - height*self.nv[k]
        intensity = self._shade(self.pos[k] - height*out, _unit(np.cross(tu,tv)))
        rgb = self.base[k] + (155.*self.cfg.contrast)*(intensity-self.reference[k])
        image = self.background.copy()
        image[active] = np.rint(rgb).clip(0,255).astype(np.uint8)
        return image
