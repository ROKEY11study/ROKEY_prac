"""Six-axis interpolation in the supplied joint units and in seconds."""

from dataclasses import dataclass
from math import ceil

import numpy as np


BLENDS = {
    "linear": (0., 1.),
    "cubic": (0., 0., 3., -2.),
    "quintic": (0., 0., 0., 10., -15., 6.),
}
METHODS = (*BLENDS, "cubic_spline", "b_spline")


def spline_coefficients(t, positions):
    """Solve the clamped cubic spline equations for knot accelerations."""
    h = np.diff(t)
    slope = np.diff(positions, axis=0) / h[:, None]
    diagonal = np.r_[2*h[0], 2*(h[:-1]+h[1:]), 2*h[-1]]
    matrix = np.diag(diagonal) + np.diag(h, -1) + np.diag(h, 1)
    rhs = 6 * np.vstack((slope[0], np.diff(slope, axis=0), -slope[-1]))
    a = np.linalg.solve(matrix, rhs)
    h2 = h[:, None]**2
    return np.stack((positions[:-1],
                     np.diff(positions, axis=0) - h2*(2*a[:-1]+a[1:])/6,
                     h2*a[:-1]/2,
                     h2*np.diff(a, axis=0)/6), axis=1)


def basis(knots, degree, t):
    """Evaluate the Cox–de Boor basis, taking a left limit at the final knot."""
    t = np.atleast_1d(t)
    spans = (t[:, None] >= knots[:-1]) & (t[:, None] < knots[1:])
    spans[t == knots[-1], np.searchsorted(knots, knots[-1])-1] = True
    values = spans.astype(float)
    for d in range(1, degree+1):
        weight_a = knots[d:-1] - knots[:-d-1]
        weight_b = knots[d+1:] - knots[1:-d]
        left = t[:, None] - knots[:-d-1]
        right = knots[d+1:] - t[:, None]
        left = np.divide(left, weight_a, out=np.zeros_like(left), where=weight_a != 0)
        right = np.divide(right, weight_b, out=np.zeros_like(right), where=weight_b != 0)
        values = left*values[:, :-1] + right*values[:, 1:]
    return values


def derivative_control(knots, degree, control):
    width = knots[degree+1:-1] - knots[1:-degree-1]
    return degree*np.diff(control, axis=0)/width[:, None]


def bspline_control(t, positions):
    """Fit a cubic B-spline through all waypoints with zero terminal velocity."""
    knots = np.r_[np.repeat(t[0], 4), t[1:-1], np.repeat(t[-1], 4)]
    identity = np.eye(len(knots)-4)
    derivative = basis(knots[1:-1], 2, t[[0, -1]]) @ derivative_control(knots, 3, identity)
    matrix = np.vstack((basis(knots, 3, t), derivative))
    control = np.linalg.solve(matrix, np.vstack((positions, np.zeros((2, 6)))))
    return knots, control


@dataclass(frozen=True)
class JointCurve:
    breakpoints: np.ndarray
    coefficients: np.ndarray
    spline_knots: np.ndarray | None = None

    def evaluate(self, timestamps, derivative=0, side="right"):
        t = np.atleast_1d(np.asarray(timestamps, dtype=float))
        if derivative not in range(4) or not np.isfinite(t).all() or np.any(t < self.breakpoints[0]) or np.any(t > self.breakpoints[-1]):
            raise ValueError("Expected derivative order 0 to 3 and times within the curve.")
        knots = self.spline_knots
        if knots is not None:
            degree, control = 3, self.coefficients
            if side == "left":
                interior = np.isin(t, self.breakpoints[1:-1])
                t = np.where(interior, np.nextafter(t, -np.inf), t)
            for _ in range(derivative):
                control = derivative_control(knots, degree, control)
                knots, degree = knots[1:-1], degree-1
            return basis(knots, degree, t) @ control

        segments = np.searchsorted(self.breakpoints, t, side=side)-1
        segments = segments.clip(0, len(self.breakpoints)-2)
        h = self.breakpoints[segments+1] - self.breakpoints[segments]
        u = (t - self.breakpoints[segments])/h
        coeff = np.polynomial.polynomial.polyder(self.coefficients[segments], derivative, axis=1)
        powers = u[:, None]**np.arange(coeff.shape[1])
        return np.einsum("ij,ijk->ik", powers, coeff) / h[:, None]**derivative

    def sample(self, period):
        if not np.isfinite(period) or period <= 0:
            raise ValueError("The sample period must be finite and positive.")
        start, end = self.breakpoints[[0, -1]]
        regular = start + period*np.arange(ceil((end-start)/period))
        regular = regular[(regular > start) & (regular < end)]
        # Use the exact knot if floating-point arithmetic produced an almost coincident regular time.
        separation = np.abs(regular[:, None]-self.breakpoints).min(axis=1)
        regular = regular[separation > np.finfo(float).eps*max(1., abs(start), abs(end))*8]
        times = np.sort(np.r_[self.breakpoints, regular])
        return times, tuple(self.evaluate(times, d) for d in range(4))


def fit_curve(method, times, positions):
    t = np.asarray(times, dtype=float)
    q = np.asarray(positions, dtype=float)
    if t.ndim != 1 or len(t) < 2 or q.shape != (len(t), 6):
        raise ValueError("Supply one six-joint vector for each of at least two timestamps.")
    if not np.isfinite(t).all() or not np.isfinite(q).all() or np.any(np.diff(t) <= 0):
        raise ValueError("Timestamps must be finite and strictly increasing, positions must be finite.")
    if method == "b_spline":
        knots, control = bspline_control(t, q)
        return JointCurve(t, control, knots)
    if method == "cubic_spline":
        return JointCurve(t, spline_coefficients(t, q))
    blend = np.asarray(BLENDS[method])
    coeff = np.diff(q, axis=0)[:, None, :]*blend[None, :, None]
    coeff[:, 0] += q[:-1]
    return JointCurve(t, coeff)
