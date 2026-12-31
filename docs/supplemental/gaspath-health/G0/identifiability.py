"""Deterministic counterexample, no site data, training or inference. Run with Python -B."""
from pathlib import Path
import ast
import hashlib
import numpy as np


def frozen_estimator(**inputs):
    # Extract the unchanged G0b estimator and its median helper, without running main or accessing data.
    path = Path(__file__).with_name('transfer.py')
    src = path.read_text(encoding='utf-8')
    if hashlib.sha256(src.encode()).hexdigest() != '4ab26c458e27b91c99da6874f788963bc3ef74addc987e64a62280aea75e1e65':
        raise ValueError('unrecognised G0b source')
    parts = [n for n in ast.walk(ast.parse(src))
             if isinstance(n, ast.FunctionDef) and n.name in ('median', 'estimate')]
    assert len(parts) == 2
    scope = dict(inputs, np=np)
    exec(compile(ast.Module(parts, type_ignores=[]), str(path), 'exec'), scope)
    return scope['estimate']


def equal(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)


def main():
    # Only the residual-transfer stage. Three earlier donors with five anchors and one match each.
    g = np.r_[np.repeat([1, 2, 3], 6), 4]
    u = np.r_[np.tile([0., 0., 0., 0., 0., 1.], 3), 1.]
    target = np.flatnonzero(g == 4)
    anchors = u == 0
    ids = np.flatnonzero((g < 4) & (u == 1))[None, :]
    estimate = frozen_estimator(g=g, A=np.array([1, 2, 3]), target=target, anchors=anchors, ids=ids)
    e = np.r_[np.tile([-.5, -.25, 0., .25, .5, .125], 3), -.25]
    ref = estimate(e)
    changed = e.copy()
    changed[target] += 1e5
    equal(estimate(changed), ref)

    def retention(delta, sign):
        obs = e + delta
        return ((obs[target] - estimate(obs)) - (e[target] - ref))[:, 0]/sign

    for sign in (-1, 1):
        for lam in (0., .5, 1.):
            shift = sign * (1-lam+lam*u)
            ratio = retention(shift, sign)
            equal(ratio, [1., 0., 1.-lam])
            print('sign, fraction, fixed/recent/transfer', sign, lam, ratio.tolist())
        equal(retention(sign*(g == 4), sign), [1., 1., 1.])

        # Two distinct explanations of exactly the same noiseless observations.
        # At early times the only observed operating point is u=0.
        v = np.r_[0., u]
        base_a = 10.+3.*v
        deviation_a = sign*v
        base_b = 10.+(3.+sign)*v
        deviation_b = np.zeros_like(v)
        equal(base_a + deviation_a, base_b + deviation_b)
        equal(base_a[0], base_b[0])
        equal(deviation_a[-1] - deviation_b[-1], sign)
    print('PASS: negative/positive controls, target isolation and ambiguous decomposition')


if __name__ == '__main__':
    main()
