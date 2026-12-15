"""024574. Loss x is measured in percentage points. The event is x >= 2."""
import math
import sys
import warnings
from fractions import Fraction as F
from pathlib import Path

import cvxpy as cp
import numpy as np

BASE = Path(__file__).resolve().parent.parent / 'fcf_bootstrap_v0_2'
sys.path.insert(0, str(BASE))
import moment_sdp as old


def features(x):
    h = max(x - 1, 0)
    return [1, x, x*x, x**3, x**4, h, h*h]


def moments(losses):
    return [sum(values, F(0))/len(losses) for values in zip(*(features(x) for x in losses))]


def shortfall_bound(m):
    mean, second = m[5:]
    var = second - mean**2
    if mean >= 1:
        return F(1)
    return var/(var + (1-mean)**2)


def squared_shortfall_certificate(m):
    """The constant 1 or the one-sided Chebyshev square in the hinge variable."""
    mean, second = m[5:]
    if mean >= 1:
        return [F(1)] + [F(0)]*6
    center = mean - (second - mean**2)/(1-mean)
    return [center**2/(1-center)**2, 0, 0, 0, 0, -2*center/(1-center)**2, 1/(1-center)**2]


def branch(coeff, above_hinge):
    p = list(coeff[:5])
    if above_hinge:
        a, b = coeff[5:]
        p[0] += b - a
        p[1] += a - 2*b
        p[2] += b
    return p


def interval_sos():
    """On [0,1] use z2'Qz2 + t*(1-t)*z1'Sz1 (quartic)."""
    q = cp.Variable((3, 3), symmetric=True)
    s = cp.Variable((2, 2), symmetric=True)
    def diag_sum(matrix, degree):
        return sum(matrix[i,j] for i in range(matrix.shape[0])
                   for j in range(matrix.shape[1]) if i+j==degree)
    coeff = [diag_sum(q,k) + diag_sum(s,k-1) - diag_sum(s,k-2) for k in range(5)]
    return coeff, [q >> 0, s >> 0]


class JointDual:
    """One reusable SOS program. Only its seven empirical moments change."""
    def __init__(self):
        self.coeff = cp.Variable(7)
        self.m = cp.Parameter(7)
        cs = [self.coeff[i] for i in range(7)]
        constraints = []
        for origin, sign, uses_h, tail, compact in [(1,-1,False,0,False),
                                                    (1,1,True,0,True),(2,1,True,1,False)]:
            shifted = old.shifted_coefficients(branch(cs, uses_h), origin, sign)
            shifted[0] -= tail
            rep, psd = interval_sos() if compact else old.sos_coefficients(2)
            constraints.extend(psd)
            constraints.extend(x == y for x,y in zip(shifted, rep))
        self.problem = cp.Problem(cp.Minimize(self.m @ self.coeff), constraints)

    def propose(self, m):
        self.m.value = list(map(float,m))
        errors = []
        for solver in ('CLARABEL','SCS'):
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    val = old.solve(self.problem, solver=solver)
                if not np.all(np.isfinite(self.coeff.value)):
                    raise ValueError('Non-finite dual coefficients')
                return self.coeff.value.copy(), dict(solver=solver, status=self.problem.status,
                    objective=val, warnings=[str(w.message) for w in caught], errors=errors)
            except Exception as exc:
                errors.append(f'{solver}: {exc!r}')
        return None, dict(status='failed', errors=errors)


def compact_to_positive(p):
    # t=u/(1+u) maps [0,infinity) onto [0,1); multiply by (1+u)^4.
    return [sum(p[j]*math.comb(4-j,k-j) for j in range(k+1)) for k in range(5)]


def certified_on_real_line(coeff):
    left = old.shifted_coefficients(branch(coeff,False), 1, -1)
    high = branch(coeff,True)
    middle = old.shifted_coefficients(high, 1, 1)
    right = old.shifted_coefficients(high, 2, 1)
    right[0] -= 1
    return (old.nonnegative_halfline(left) and old.nonnegative_halfline(compact_to_positive(middle))
            and old.nonnegative_halfline(right))


def objective(coeff, m):
    return sum(a*b for a,b in zip(coeff,m))


def certified_fit(model, m, raw_coeff=None):
    proposed, log = model.propose(m)
    choices = [('shortfall_square', squared_shortfall_certificate(m), F(0))]
    if raw_coeff is not None:
        choices.append(('raw_fourth', list(raw_coeff)+[F(0),F(0)], F(0)))
    if proposed is not None:
        base = [F(str(round(float(v),13))) for v in proposed]
        for epsilon in [F(0)] + [F(10)**k for k in range(-13,0)]:
            q = base.copy()
            q[0] += epsilon
            q[4] += epsilon
            if certified_on_real_line(q):
                choices.append(('piecewise_SOS',q,epsilon))
                break
        else:
            log['repair_failed'] = True
    origin, coeff, eps = min(choices, key=lambda c: objective(c[1],m))
    if not certified_on_real_line(coeff):
        raise ValueError(f'Invalid {origin} certificate')
    val = objective(coeff,m)
    if not 0 <= val <= 1:
        raise ValueError(f'Certified objective outside [0,1]: {float(val)}')
    return dict(upper_exact=str(val), upper=old.outward_float(val,1),
                coefficients=list(map(str,coeff)), source=origin, lift_epsilon=str(eps),
                numerical=log)
