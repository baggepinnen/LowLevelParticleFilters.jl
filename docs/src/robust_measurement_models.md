# Distributionally robust measurement updates

The measurement models [`WassersteinMeasurementModel`](@ref) and [`KLMeasurementModel`](@ref) modify the correction of another measurement model such that the filter becomes less sensitive to errors in the dynamics and noise models. Both act on the joint Gaussian approximation of the predicted state and the measurement that the inner model provides (see [`LowLevelParticleFilters.output_moments`](@ref)):

- [`WassersteinMeasurementModel`](@ref) computes the minimax estimator over all joint distributions within type-2 Wasserstein distance ``ρ`` of the nominal one (Shafieezadeh-Abadeh, Nguyen, Kuhn and Mohajerin Esfahani, "Wasserstein Distributionally Robust Kalman Filtering", NeurIPS 2018). The least favorable distribution is Gaussian with a covariance ``S^*`` that is computed by the Frank–Wolfe method in [`LowLevelParticleFilters.wasserstein_worst_case`](@ref), and the correction is the Kalman update computed with ``S^*``.
- [`KLMeasurementModel`](@ref) inflates the predicted covariance to ``(P^{-1} - θI)^{-1}``, where ``θ`` is chosen such that the relative entropy of the perturbation equals ``c``, and then applies the correction of the inner model. In a filter with a linear model and independent dynamics and measurement noise, this is the robust filter of Levy and Nikoukhah ("Robust state space filtering under incremental model perturbations subject to a relative entropy tolerance", IEEE TAC 2013), except that the initial covariance is inflated as well; with EKF or UKF inner models, it is the corresponding approximation.

Over many time steps, both act mainly as an inflation of the propagated covariance, whose magnitude is set by the radius and whose shape is determined by the worst-case problem. They do not reject outliers: the estimators are affine in the measurement. For outliers, see [Missing data and outliers](@ref).

The Wasserstein radius bounds the root-mean-square displacement of the joint distribution of state and measurement in the chosen coordinates, so its value depends on the scaling of the variables. In practice, it is a tuning parameter, which is selected, e.g., by minimizing the estimation error on simulated data that represent the expected model errors. In the example below, the robust filters are worse than the Kalman filter when the model is correct.

## Example: uncertain dynamics

The following system with an uncertain coefficient ``δ`` is a standard benchmark in robust filtering (Sayed, IEEE TAC 2001):
```math
x^+ = \begin{bmatrix} 0.9802 & 0.0196 + 0.099δ \\ 0 & 0.9802 \end{bmatrix} x + w, \quad y = \begin{bmatrix} 1 & -1 \end{bmatrix} x + v
```
The filters use the nominal model ``δ = 0``, the data are generated with ``δ = 1``. A robust measurement model is passed to the constructor of an [`ExtendedKalmanFilter`](@ref) with linear dynamics; with a linear measurement model as inner model, the filter performs the same operations as a [`KalmanFilter`](@ref), except for the correction.

```@example ROBUST
using LowLevelParticleFilters, LinearAlgebra, Random, Statistics, Plots
A(δ) = [0.9802 0.0196+0.099δ; 0 0.9802]
C = [1.0 -1.0]
Q = [1.9608 0.0195; 0.0195 1.9605]
R = fill(1.0, 1, 1)
d0 = LowLevelParticleFilters.SimpleMvNormal(zeros(2), Matrix(1.0I, 2, 2))
A0 = A(0.0)

kf = KalmanFilter(A0, zeros(2, 0), C, zeros(1, 0), Q, R, d0)
lin = LinearMeasurementModel(C, 0, R)
make_filter(mm) = ExtendedKalmanFilter((x, u, p, t) -> A0 * x, mm, Q, d0; nu = 0, Ajac = (x, u, p, t) -> A0)
wkf = make_filter(WassersteinMeasurementModel(lin, 0.15))
klkf = make_filter(KLMeasurementModel(lin, 1e-4))

# Data generated with δ = 1
true_kf = KalmanFilter(A(1.0), zeros(2, 0), C, zeros(1, 0), Q, R, d0)
T = 300
u = [zeros(0) for _ in 1:T]
Random.seed!(0)
data = [simulate(true_kf, u) for _ in 1:50]

mse(f) = mean(data) do (x, _, y)
    sol = forward_trajectory(f, u, y)
    mean(sum(abs2, sol.xt[t] - x[t]) for t in 50:T)
end
(Kalman = mse(kf), Wasserstein = mse(wkf), KL = mse(klkf))
```

The robust filters reduce the estimation error substantially for this model error. The radii were selected by minimizing the error on simulated trajectories with ``δ`` drawn uniformly from ``[-1, 1]``; for ``δ = 0`` the robust filters are worse than the Kalman filter.

The plot shows one trajectory. The 95 % band of the Kalman filter does not contain the true state over long intervals, while the wider band of the Wasserstein filter does:
```@example ROBUST
x, _, y = data[1]
solk = forward_trajectory(kf, u, y)
solw = forward_trajectory(wkf, u, y)
plot(solk; plotx = false, plotxt = true, plotRt = true, ploty = false, plotyh = false, name = "KF", c = :gray, layout = (2, 1), size = (800, 500))
plot!(solw; plotx = false, plotxt = true, plotRt = true, ploty = false, plotyh = false, name = "Wasserstein", c = 1)
plot!(solk.t, reduce(hcat, x)'; sp = [1 2], c = :black, label = ["x1 true" "x2 true"])
```

## Computational cost

A correction with [`WassersteinMeasurementModel`](@ref) solves a convex program by the Frank–Wolfe method. Each iteration requires an eigendecomposition of an `nx × nx` matrix, a few matrix products of size `(nx + ny) × nx`, and a line search with Cholesky factorizations of `ny × ny` matrices; the number of iterations grows with the radius (typically 2 to 30). For `nx = 32` and `ny = 16`, a correction takes 0.7 to 1.6 ms on one core of a current processor, 70 to 160 times the time of a Kalman correction; most of it is spent in the eigendecompositions. The iteration counts of all corrections are collected in `model.stats`; a correction whose worst-case problem did not converge emits a warning. A correction with [`KLMeasurementModel`](@ref) requires one eigendecomposition of the predicted covariance and a scalar root search.

## Limitations

The robust models require a filter that stores the covariance of its estimate ([`KalmanFilter`](@ref), [`ExtendedKalmanFilter`](@ref), [`UnscentedKalmanFilter`](@ref), [`IteratedExtendedKalmanFilter`](@ref)). The smoothers of the package do not account for the robust correction, automatic differentiation with respect to the radius does not give correct derivatives, and a cross-covariance between the dynamics and measurement noise is not supported.

## Variants for analysis

Two options of [`WassersteinMeasurementModel`](@ref) separate the effect of the robust gain from that of the propagated worst-case covariance: `propagate_worst_case = false` combines the robust gain with the nominal covariance update, and `nominal_gain = true` propagates the worst-case covariance but updates the mean with the nominal gain.
