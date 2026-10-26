"""Read-only numerical comparison of the guide model and POLCAM pupil fields.

Run with Python + numpy/scipy/Pillow. Outputs stay beside this script.
POLCAM equations transcribed from Lew-Lab/RoSE-O_POLCAM/utils/computeBasis.m,
Git blob 07c4f2fcfe29cbae1feb299474160af71db1cb1b, lines 30-50.
This checks mathematical agreement, not experimental adequacy for nanorods.
"""
from pathlib import Path
import importlib.util
import json
import sys

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[4]
GUIDE = ROOT / "docs/guides/Signal Processing Guide/optics_simulation.py"
spec = importlib.util.spec_from_file_location("guide_optics", GUIDE)
guide = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guide)


def polcam_fields(q, chi, ns, no):
    """Six fields, indexed [ray, detected x/y, source x/y/z].

    q = no*rho. Expressing the original cos(asin(...)) factors through
    complex square roots also permits intensity integration above q=ns.
    """
    co = np.sqrt(1 - (q / no)**2 + 0j)
    cs = np.sqrt(1 - (q / ns)**2 + 0j)
    a = cs / co
    ts = 2 * no / (no + ns * a)
    tpxy = 2 * no / (no + ns / a)
    tpz = 2 * no / (ns + no * a)
    c, s = np.cos(chi), np.sin(chi)
    es = np.column_stack((-s * ts, c * ts, np.zeros(len(q))))
    ep = np.column_stack((c * co * tpxy, s * co * tpxy, -q / ns * tpz))
    ex = (c[:, None] * ep - s[:, None] * es) / np.sqrt(co)[:, None]
    ey = (s[:, None] * ep + c[:, None] * es) / np.sqrt(co)[:, None]
    return np.stack((ex, ey), axis=1)


def guide_fields(q, chi, ns, no):
    cs, co = np.sqrt(1 - (q/ns)**2), np.sqrt(1 - (q/no)**2)
    ts = 2*ns*cs / (ns*cs + no*co)
    tp = 2*ns*cs / (no*cs + ns*co)
    c, s, p = np.cos(chi), np.sin(chi), tp*cs
    factor = (np.sqrt(co)/cs)[:, None]
    ex = factor*np.column_stack((p*c*c+ts*s*s, (p-ts)*c*s, -tp*q/ns*c))
    ey = factor*np.column_stack(((p-ts)*c*s, p*s*s+ts*c*c, -tp*q/ns*s))
    return np.stack((ex, ey), axis=1)


def response(fields, weights, ns):
    out = []
    for angle in np.deg2rad([0, 45, 90, 135]):
        f = fields[:, 0]*np.cos(angle) + fields[:, 1]*np.sin(angle)
        out.append(np.einsum('na,nb,n->ab', f, f.conj(), weights).real/(4*np.pi*ns**2))
    return np.asarray(out)


def circular_response(inner, outer, ns, no, order):
    # Split at the critical radius to resolve the square-root behaviour.
    bounds = [inner] + ([ns] if inner < ns < outer else []) + [outer]
    nodes, weights = np.polynomial.legendre.leggauss(order)
    total = np.zeros((4, 3, 3))
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        radius = lo + (nodes+1)*(hi-lo)/2
        radial_weight = weights*(hi-lo)/2
        q, chi = np.meshgrid(radius, np.arange(64)*2*np.pi/64, indexing='ij')
        area = np.broadcast_to((radius*radial_weight)[:, None]*2*np.pi/64, q.shape)
        total += response(polcam_fields(q.ravel(), chi.ravel(), ns, no), area.ravel(), ns)
    return total


def contrast(r, theta):
    d = np.array([np.sin(np.deg2rad(theta)), 0, np.cos(np.deg2rad(theta))])
    y = np.einsum('a,jab,b->j', d, r, d)
    return float(np.hypot((y[0]-y[2])/(y[0]+y[2]), (y[1]-y[3])/(y[1]+y[3])))


def main():
    results = {'provenance': {
        'guide': str(GUIDE),
        'polcam_url': 'https://github.com/Lew-Lab/RoSE-O_POLCAM/blob/main/utils/computeBasis.m',
        'polcam_git_blob': '07c4f2fcfe29cbae1feb299474160af71db1cb1b',
        'comparison': 'identical indices/pupil; all six complex field components',
    }, 'field_checks': [], 'actual_guide_response_checks': [], 'optics_examples': []}
    for ns, no in [(1.33, 1.5126818092912566), (1.398, 1.5126818092912566),
                   (1.47, 1.5126818092912566), (1.33, 1.33)]:
        q, chi = np.meshgrid(np.linspace(0, 1.30, 301), np.linspace(0, 2*np.pi, 73), indexing='ij')
        ours = guide_fields(q.ravel(), chi.ravel(), ns, no)
        theirs = polcam_fields(q.ravel(), chi.ravel(), ns, no)
        error = float(np.max(np.abs(theirs - (no/ns)*ours))/np.max(np.abs(theirs)))
        assert error < 1e-12
        results['field_checks'].append({'n_sample': ns, 'n_oil': no,
                                        'max_error_relative_to_peak_field': error})
        for mask in ['r85', 'r87']:
            file = guide.HERE / (mask+'_pupil_transmission.tif')
            model = guide.build_model(file, n_sample=ns, n_oil=no)
            q, chi, area = guide._image_grid(file, (500, 500), 350, 1.30, 'transmit', 0, False)
            theirs_r = response(polcam_fields(q, chi, ns, no), area, ns)/(no/ns)**2
            err = float(np.max(np.abs(theirs_r-model['response']))/np.max(np.abs(model['response'])))
            assert err < 1e-12
            results['actual_guide_response_checks'].append({'mask': mask, 'n_sample': ns,
                                                           'max_scaled_response_relative_error': err})
    for label, inner, outer, no in [
        ('R85 circular approximation', .39, 1.30, 1.5126818092912566),
        ('same optics without central hole', 0, 1.30, 1.5126818092912566),
        ('filled NA 1.40 with same indices', 0, 1.40, 1.5126818092912566),
        ('POLCAM code defaults', 0, 1.40, 1.515),
    ]:
        r = circular_response(inner, outer, 1.33, no, 512)
        r2 = circular_response(inner, outer, 1.33, no, 256)
        convergence = float(np.max(np.abs(r-r2))/np.max(np.abs(r)))
        assert convergence < 1e-5
        results['optics_examples'].append({'label': label, 'inner_na': inner, 'outer_na': outer,
                                          'r_at_theta_45': contrast(r,45), 'r_at_theta_90': contrast(r,90),
                                          'quadrature_relative_change_256_to_512': convergence})
    out = Path(__file__).with_name('comparison_results.json')
    out.write_text(json.dumps(results, indent=2)+'\n')
    print(json.dumps(results, indent=2))


if __name__ == '__main__':
    main()
