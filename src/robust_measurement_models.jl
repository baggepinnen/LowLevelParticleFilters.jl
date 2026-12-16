## Distributionally robust measurement models ==================================
#
# WassersteinMeasurementModel: Shafieezadeh-Abadeh, Nguyen, Kuhn and Mohajerin Esfahani,
# "Wasserstein Distributionally Robust Kalman Filtering", NeurIPS 2018.
# KLMeasurementModel: Levy and Nikoukhah, "Robust state space filtering under incremental model
# perturbations subject to a relative entropy tolerance", IEEE TAC 2013.

_wdr_sym(A) = (A + A') / 2

"""
    gelbrich_distance(S, Σ)

Gelbrich distance between zero-mean distributions with covariances `S` and `Σ`. It equals the
type-2 Wasserstein distance when both distributions are Gaussian and is a lower bound otherwise.
"""
function gelbrich_distance(S, Σ)
    Σh = sqrt(Symmetric(Σ))
    M = Symmetric(Σh * S * Σh)
    sqrt(max(tr(S) + tr(Σ) - 2 * sum(sqrt ∘ (x -> max(x, 0.0)), eigvals(M)), 0.0))
end

# Minimum mean-square error tr(Sxx - Sxy Syy⁻¹ Syx) of an estimate of the first nx components of a
# Gaussian vector with covariance S from the remaining components
function wdr_mmse(S, nx)
    Sxx, Sxy, Syy = wdr_blocks(S, nx)
    tr(Sxx - Sxy * (cholesky(Symmetric(Syy)) \ Sxy'))
end

function wdr_blocks(S, nx)
    @views S[1:nx, 1:nx], S[1:nx, nx+1:end], S[nx+1:end, nx+1:end]
end


#=
    L, γ, q = gelbrich_linear_oracle(D, Σ, ρ)

Solve `max tr(D L)` subject to `gelbrich_distance(L, Σ) ≤ ρ` for symmetric positive semidefinite
`D` and positive definite `Σ`. The maximizer is `L = γ²(γI - D)⁻¹ Σ (γI - D)⁻¹`, where
`γ > λmax(D)` is the unique root of `tr(Σ (I - γ(γI - D)⁻¹)²) = ρ²`. The root is found by
bisection on the logarithm of the separation `s = γ - λmax(D)`, so that separations far below
the machine precision of `λmax(D)` are resolved. `q = γρ² + γ tr(Σ D (γI - D)⁻¹)` is the value
of the Lagrange dual at `γ`, an upper bound on the optimal value for every `γ > λmax(D)`.
=#
function gelbrich_linear_oracle(D, Σ, ρ; reltol = 1e-12, maxiter = 500)
    λ, V = eigen(Symmetric(D))
    σ = diag(V' * Σ * V)
    λmax = λ[end]
    d = λmax .- λ # γ - λᵢ = dᵢ + s
    g(s) = sum(σ[i] * (λ[i] / (d[i] + s))^2 for i in eachindex(λ))
    # g is decreasing in s and g(s) ≤ Σᵢ σᵢλᵢ² / s²
    lo, hi = floatmin(Float64), sqrt(sum(σ .* λ .^ 2)) / ρ
    if g(lo) <= ρ^2
        s = lo # only possible when σ vanishes along the top eigenvector (Σ singular)
    else
        for _ in 1:maxiter
            mid = sqrt(lo) * sqrt(hi)
            g(mid) > ρ^2 ? (lo = mid) : (hi = mid)
            hi <= lo * (1 + reltol) && break
        end
        s = hi
    end
    γ = λmax + s
    t = γ ./ (d .+ s)
    T = V * Diagonal(t) * V'
    q = γ * ρ^2 + γ * sum(σ[i] * λ[i] / (d[i] + s) for i in eachindex(λ))
    _wdr_sym(T * Σ * T), γ, q
end

"""
    S, info = wasserstein_worst_case(Σ, nx, ρ; tol = 1e-8, maxiter = 1000)

Least favorable covariance of the Wasserstein distributionally robust estimation problem

```math
\\max_S \\operatorname{tr}\\left(S_{xx} - S_{xy} S_{yy}^{-1} S_{yx}\\right) \\quad \\text{subject to} \\quad G(S, Σ) ≤ ρ
```

where `G` is the Gelbrich distance ([`LowLevelParticleFilters.gelbrich_distance`](@ref)) and the
first `nx` components are estimated from the remaining ones, for positive definite `Σ` and `ρ ≥ 0`, solved by the Frank–Wolfe method with a line search by regula falsi on the derivative of the
objective along the search direction. The linear subproblem only requires an eigendecomposition
of the `nx × nx` matrix `I + KKᵀ`, since the gradient `[I -K]ᵀ[I -K]` has rank `nx`.
The duality gap `q - tr(∇f(S) S)`, with `q` the Lagrange dual bound of the linear subproblem
`max tr(∇f(S) L)` over the ball, is an upper bound on the suboptimality of `S`; the iteration
stops when it is below `tol` times the objective. `info` contains the number of iterations, the gap at
the returned `S`, whether the tolerance was reached (`converged`), and the gain `K = Sxy Syy⁻¹`.
A gap that is negative beyond the tolerance results from rounding errors, e.g., for a very
ill-conditioned `Σ`; the iteration then stops with `converged = false`. The computations use the
precision of `Float64` and the `LinearAlgebra` eigendecomposition. For a static matrix `Σ`
(StaticArrays), the computations use static arrays and allocate no heap memory beyond the
workspace; `nx` may then be given as `Val(nx)` for type stability.
"""
#=
Buffers of the Frank–Wolfe method. The gain is stored transposed, Kt = Syy⁻¹Syx (ny × nx). For
mutable arrays the fields are updated in place; for static arrays, `@bangbang` rebinds the fields of
the (mutable) workspace to new values, so the same code serves both.
=#
mutable struct WDRWorkspace{MS, MK, MYY, MKK, MW, V}
    nx::Int
    ny::Int
    Σ::MS      # n × n
    S::MS
    L::MS
    Δ::MS
    Kt::MK     # gain of S, ny × nx
    Ka::MK     # gain of S + αΔ in the line search
    tyx::MK
    Syy::MYY   # ny × ny
    KK::MKK    # nx × nx
    WY::MKK
    W::MW      # n × nx
    Y::MW
    WA::MW
    T::MW
    σ::V       # nx
    a::V
end
function WDRWorkspace(Σ::AbstractMatrix, nx::Integer)
    n = size(Σ, 1)
    ny = n - nx
    m(r, c) = zeros(r, c)
    WDRWorkspace(nx, ny, Matrix{Float64}(Σ), m(n, n), m(n, n), m(n, n), m(ny, nx), m(ny, nx), m(ny, nx),
        m(ny, ny), m(nx, nx), m(nx, nx), m(n, nx), m(n, nx), m(n, nx), m(n, nx), zeros(nx), zeros(nx))
end
function WDRWorkspace(Σ::StaticMatrix{N, N}, ::Val{NX}) where {N, NX}
    NY = N - NX
    T = float(eltype(Σ))
    z(r, c) = zeros(SMatrix{r, c, T})
    WDRWorkspace(NX, NY, SMatrix{N, N, T}(Σ), z(N, N), z(N, N), z(N, N), z(NY, NX), z(NY, NX), z(NY, NX),
        z(NY, NY), z(NX, NX), z(NX, NX), z(N, NX), z(N, NX), z(N, NX), z(N, NX), zeros(SVector{NX, T}), zeros(SVector{NX, T}))
end
WDRWorkspace(Σ::StaticMatrix, nx::Integer) = WDRWorkspace(Σ, Val(nx))
WDRWorkspace(Σ::AbstractMatrix, ::Val{NX}) where NX = WDRWorkspace(Σ, NX)

# Blocks of an n × n matrix, given a matrix with the size of the transposed gain (ny × nx)
_xx(S, K) = (nx = size(K, 2); view(S, 1:nx, 1:nx))
_yx(S, K) = (nx = size(K, 2); n = size(S, 1); view(S, nx+1:n, 1:nx))
_yy(S, K) = (nx = size(K, 2); n = size(S, 1); view(S, nx+1:n, nx+1:n))
_xx(S::StaticMatrix, ::StaticMatrix{NY, NX}) where {NY, NX} = S[StaticArrays.SUnitRange{1, NX}(), StaticArrays.SUnitRange{1, NX}()]
_yx(S::StaticMatrix, ::StaticMatrix{NY, NX}) where {NY, NX} = S[StaticArrays.SUnitRange{NX + 1, NY}(), StaticArrays.SUnitRange{1, NX}()]
_yy(S::StaticMatrix, ::StaticMatrix{NY, NX}) where {NY, NX} = S[StaticArrays.SUnitRange{NX + 1, NY}(), StaticArrays.SUnitRange{NX + 1, NY}()]

_mutable(x) = MaybeInplace.setindex_trait(x) === MaybeInplace.CanSetindex()

# Y \ K for symmetric positive definite Y, in place (overwriting Y and K) when they are mutable
_cholsolve!!(Y, K) = _mutable(K) ? ldiv!(cholesky!(Symmetric(Y)), K) : cholesky(Symmetric(Y)) \ K

# K = (Syy + αΔyy)⁻¹ (Syx + αΔyx), using the buffers K and Y
function _gain!!(K, Y, S, α, Δ)
    @bangbang Y .= _yy(S, K) .+ α .* _yy(Δ, K)
    @bangbang K .= _yx(S, K) .+ α .* _yx(Δ, K)
    _cholsolve!!(Y, K)
end

function _addI!!(K)
    _mutable(K) || return K + I
    for i in axes(K, 1)
        K[i, i] += 1
    end
    K
end

_symeigen!!(K) = (E = _mutable(K) ? eigen!(Symmetric(K)) : eigen(Symmetric(K)); (E.values, E.vectors))

# W = MᵀUΛ^{-1/2} with Mᵀ = [I; -K]
function _eigvecs!!(W, U, Kt, λ)
    _mutable(W) || return vcat(U, -Kt * U) .* (1 ./ sqrt.(λ))'
    nx = size(U, 1)
    n = size(W, 1)
    @views begin
        W[1:nx, :] .= U
        mul!(W[nx+1:n, :], Kt, U, -1, 0)
    end
    for j in 1:nx, i in 1:n
        W[i, j] /= sqrt(λ[j])
    end
    W
end

# σⱼ = wⱼᵀyⱼ for the columns of W and Y
function _coldots!!(σ, W, Y)
    _mutable(σ) || return typeof(σ)(ntuple(j -> dot(W[:, j], Y[:, j]), Val(length(σ))))
    for j in eachindex(σ)
        σ[j] = @views dot(W[:, j], Y[:, j])
    end
    σ
end

# tr(M X Mᵀ) with M = [I -K], K = Ktᵀ
function wdr_trMXM(ws, Kt, X)
    @bangbang ws.tyx = _yy(X, Kt) × Kt
    tr(_xx(X, Kt)) - 2dot(Kt, _yx(X, Kt)) + dot(Kt, ws.tyx)
end

# Objective tr(Sxx - Sxy Syy⁻¹ Syx) given the gain of S
wdr_objective(Kt, S) = tr(_xx(S, Kt)) - dot(Kt, _yx(S, Kt))

#=
Linear subproblem max tr(D L) over the Gelbrich ball for D = MᵀM, M = [I -K], with K = ws.Ktᵀ. D
has rank nx, and its nonzero eigenvalues λᵢ are those of MMᵀ = I + KKᵀ = UΛUᵀ, with eigenvectors
W = MᵀUΛ^{-1/2}. The maximizer L = TΣT with T = γ(γI - D)⁻¹ = I + W diag(aᵢ) Wᵀ,
aᵢ = λᵢ/(γ - λᵢ), is formed from products with inner dimension nx. Returns the Lagrange dual bound
q at γ.
=#
function wdr_oracle!(ws, ρ; reltol = 1e-12, maxiter = 500)
    @bangbang ws.KK = ws.Kt' × ws.Kt
    ws.KK = _addI!!(ws.KK)
    λ, U = _symeigen!!(ws.KK)
    ws.W = _eigvecs!!(ws.W, U, ws.Kt, λ)
    @bangbang ws.Y = ws.Σ × ws.W
    ws.σ = _coldots!!(ws.σ, ws.W, ws.Y)
    σ = ws.σ
    nx = length(λ)
    λmax = λ[end]
    g(s) = sum(σ[i] * (λ[i] / (λmax - λ[i] + s))^2 for i in 1:nx)
    lo, hi = floatmin(Float64), sqrt(sum(σ[i] * λ[i]^2 for i in 1:nx)) / ρ
    if g(lo) <= ρ^2
        s = lo # only possible when σ vanishes along the top eigenvector (Σ singular)
    else
        for _ in 1:maxiter # bisection on log(s)
            mid = sqrt(lo) * sqrt(hi)
            g(mid) > ρ^2 ? (lo = mid) : (hi = mid)
            hi <= lo * (1 + reltol) && break
        end
        s = hi
    end
    γ = λmax + s
    @bangbang ws.a .= λ ./ (λmax .- λ .+ s)
    q = γ * ρ^2 + γ * dot(σ, ws.a)
    # L = Σ + WA Yᵀ + Y WAᵀ + WA (Wᵀ Y) WAᵀ with WA = W diag(a)
    @bangbang ws.WA .= ws.W .* ws.a'
    @bangbang ws.WY = ws.W' × ws.Y
    @bangbang ws.T = ws.WA × ws.WY
    @bangbang ws.L .= ws.Σ
    @bangbang ws.L += ws.WA × ws.Y'
    @bangbang ws.L += ws.Y × ws.WA'
    @bangbang ws.L += ws.T × ws.WA'
    ws.L = symmetrize(ws.L)
    q
end

function wasserstein_worst_case(Σ, nx, ρ; tol = 1e-8, maxiter = 1000)
    ρ >= 0 || throw(ArgumentError("The radius ρ must be nonnegative, got $ρ"))
    Σs = _wdr_sym(Σ)
    isposdef(Symmetric(Σs)) || throw(ArgumentError("The nominal covariance must be positive definite."))
    ws = WDRWorkspace(Σs, nx)
    @bangbang ws.S .= ws.Σ
    ws.Kt = _gain!!(ws.Kt, ws.Syy, ws.S, 0.0, ws.S)
    if ρ == 0
        return copy(ws.S), (; iterations = 0, gap = 0.0, converged = true, K = copy(ws.Kt'))
    end
    # gap = q - tr(D S) bounds the suboptimality; a gap negative beyond the tolerance indicates loss
    # of precision, not convergence
    certificate() = wdr_oracle!(ws, ρ) - wdr_trMXM(ws, ws.Kt, ws.S)
    gapok(gap) = (f = wdr_objective(ws.Kt, ws.S); -tol * f <= gap <= tol * f)
    k = 0
    gap = certificate()
    converged = gapok(gap)
    while !converged && k < maxiter && gap > 0
        k += 1
        @bangbang ws.Δ .= ws.L .- ws.S
        # φ(α) = objective(S + αΔ) is concave with φ'(α) = tr(D(α)Δ), decreasing in α; φ'(0) = gap > 0
        dφ(α) = (ws.Ka = _gain!!(ws.Ka, ws.Syy, ws.S, α, ws.Δ); wdr_trMXM(ws, ws.Ka, ws.Δ))
        d1 = dφ(1.0)
        if d1 >= 0
            α = 1.0
        else # Illinois variant of regula falsi for the root of φ' on (0, 1)
            a, fa, b, fb = 0.0, gap, 1.0, d1
            α = 0.5
            side = 0
            for _ in 1:60
                α = (a * fb - b * fa) / (fb - fa)
                fα = dφ(α)
                if fα > 0
                    a, fa = α, fα
                    side == 1 && (fb /= 2)
                    side = 1
                else
                    b, fb = α, fα
                    side == -1 && (fa /= 2)
                    side = -1
                end
                (b - a <= 1e-10 || abs(fα) <= 1e-3 * tol * gap) && break
            end
        end
        @bangbang ws.S .+= α .* ws.Δ
        ws.Kt = _gain!!(ws.Kt, ws.Syy, ws.S, 0.0, ws.S)
        gap = certificate()
        converged = gapok(gap)
    end
    copy(ws.S), (; iterations = k, gap, converged, K = copy(ws.Kt'))
end

"""
    worst_case_mse(K, Σ, nx, ρ)

Worst-case mean-square error of the affine estimator `x̂ = μx + K(y - μy)` over all distributions
within type-2 Wasserstein distance `ρ` of `N(μ, Σ)`. For a distribution with mean `μ + m` and
covariance `S`, the error is `tr(MSMᵀ) + ‖Mm‖²` with `M = [I -K]`. Mean shifts do not increase the
maximum: for `γ > λmax(MᵀM)`, the term `‖Mm‖² - γ‖m‖²` is nonpositive, so the Lagrange dual bound of the
covariance problem also bounds the error of distributions with shifted mean, and the maximum is
attained at mean `μ`.
"""
function worst_case_mse(K, Σ, nx, ρ)
    ρ >= 0 || throw(ArgumentError("The radius ρ must be nonnegative, got $ρ"))
    ws = WDRWorkspace(_wdr_sym(Σ), nx)
    ws.Kt = Σ isa StaticArray ? typeof(ws.Kt)(K') : Matrix{Float64}(K')
    ρ == 0 && return wdr_trMXM(ws, ws.Kt, ws.Σ)
    wdr_oracle!(ws, ρ)
    wdr_trMXM(ws, ws.Kt, ws.L)
end

## Measurement models ========================================================================

function check_robust_inner(inner, name)
    inner isa Union{LinearMeasurementModel, EKFMeasurementModel, UKFMeasurementModel} ||
        throw(ArgumentError("The inner measurement model of a $name must be a LinearMeasurementModel, EKFMeasurementModel or UKFMeasurementModel, got $(nameof(typeof(inner)))."))
    hasproperty(inner, :R12) && inner.R12 !== nothing &&
        throw(ArgumentError("A cross-covariance R12 between the dynamics and measurement noise is not supported by $name."))
end

# The robust corrections read and write the covariance kf.R of the state estimate
function check_covariance_form(kf, name)
    kf isa Union{SqKalmanFilter, SqExtendedKalmanFilter, EnsembleKalmanFilter} &&
        throw(ArgumentError("$name requires a filter that stores the covariance of its estimate (KalmanFilter, ExtendedKalmanFilter, UnscentedKalmanFilter, IteratedExtendedKalmanFilter), got $(nameof(typeof(kf)))."))
end

# Innovation of the inner model, which may be customized for a UKFMeasurementModel
robust_innovation(inner::UKFMeasurementModel, y, ŷ) = inner.innovation(y, ŷ)
robust_innovation(inner, y, ŷ) = y .- ŷ

# Static arrays are kept, other arrays are converted to dense matrices for the solvers
_dense_or_static(X::StaticArray) = X
_dense_or_static(X) = Matrix(X)
# The state dimension, as a type parameter for static arrays
_dimension(x::StaticArray) = Val(length(x))
_dimension(x) = length(x)

# Convert a result computed with dense arrays to the type stored in the filter
_like(::SVector{N}, v) where N = SVector{N}(v)
_like(::SMatrix{N, M}, A) where {N, M} = SMatrix{N, M}(A)
_like(_, v) = v

"""
    WassersteinMeasurementModel(inner, ρ; tol = 1e-8, maxiter = 1000)

Measurement model whose correction is the minimax estimator over all joint distributions of the
predicted state and the measurement within type-2 Wasserstein distance `ρ` of the nominal
Gaussian. The nominal distribution is determined by the predicted mean `x̂` and covariance `P` of
the filter and by the measurement model `inner` (a [`LinearMeasurementModel`](@ref),
[`EKFMeasurementModel`](@ref) or [`UKFMeasurementModel`](@ref)), which provides the predicted output `ŷ`, its covariance `S` (including the
measurement noise) and the cross-covariance `Pxy`:

    (x, y) ~ N([x̂; ŷ], Σ),   Σ = [P Pxy; Pxyᵀ S]

The least favorable distribution is Gaussian with covariance `S*` (see
[`wasserstein_worst_case`](@ref)); the correction is the Kalman update computed with `S*`:

    K = S*xy (S*yy)⁻¹,   x̂⁺ = x̂ + K(y - ŷ),   P⁺ = S*xx - K S*yx

With `ρ = 0` the correction equals that of `inner`. Passed to the constructor of an
[`ExtendedKalmanFilter`](@ref) with linear dynamics and a [`LinearMeasurementModel`](@ref) as
`inner`, the filter of Shafieezadeh-Abadeh et al. (2018) is obtained; the filter then uses the
model in [`forward_trajectory`](@ref), [`loglik`](@ref) etc. The model may also be passed to
[`correct!`](@ref) of any Kalman-type filter.

The robust update inflates the propagated covariance in the directions determined by the
worst-case problem; it does not reject outliers, since the estimator is affine in the measurement.
The radius `ρ` is a tuning parameter, see the tutorial
[Distributionally robust measurement updates](@ref). The least favorable covariance is computed
by [`LowLevelParticleFilters.wasserstein_worst_case`](@ref), with tolerance `tol` and at most
`maxiter` iterations; each iteration requires an eigendecomposition of an `nx × nx` matrix.

# Extended help
Two variants that are not part of the original method separate the effect of the robust gain from
the effect of the propagated worst-case covariance:

- `propagate_worst_case = false`: the robust gain is used, and the posterior covariance is the
  error covariance of that gain under the nominal model, `P - KPxyᵀ - PxyKᵀ + KSKᵀ`.
- `nominal_gain = true`: the worst-case posterior covariance is used as in the original method,
  and the mean is updated with the nominal Kalman gain `Pxy S⁻¹`.

- `propagate_worst_case = false` and `nominal_gain = true` cannot be combined.

`model.stats` collects the number of Frank–Wolfe iterations of each correction. The vector is
shared by all filters that use the model and is not emptied by `reset!`; it can be emptied with
`empty!(model.stats)`.

The correction returns, in addition to `(; ll, e, S, Sᵪ, K)`, the fields `converged` and `gap` of
the solution of the worst-case problem; a correction whose solution did not converge emits a
warning. `ll` is the log-density of the innovation under the least favorable distribution, and
`S` its covariance `S*yy`.

# Limitations
- The filter must store the covariance of its estimate; square-root and ensemble filters are not
  supported.
- The smoothers of the package combine the stored predictions with the corrected estimates under
  the nominal model; smoothing a trajectory that was filtered with this model gives covariances
  that are not those of a robust smoother.
- The worst-case covariance is computed by an iterative method with bisections, so automatic
  differentiation with respect to `ρ` does not give correct derivatives.
- A cross-covariance `R12` between the dynamics and measurement noise is not supported.
"""
struct WassersteinMeasurementModel{M <: AbstractMeasurementModel, T, RT} <: AbstractMeasurementModel
    inner::M
    ρ::T
    ny::Int
    R2::RT
    tol::Float64
    maxiter::Int
    stats::Vector{Int}
    propagate_worst_case::Bool
    nominal_gain::Bool
end
function WassersteinMeasurementModel(inner::AbstractMeasurementModel, ρ; tol = 1e-8, maxiter = 1000,
        propagate_worst_case = true, nominal_gain = false)
    check_robust_inner(inner, "WassersteinMeasurementModel")
    ρ >= 0 || throw(ArgumentError("The radius ρ must be nonnegative, got $ρ"))
    tol > 0 || throw(ArgumentError("The tolerance must be positive, got $tol"))
    maxiter >= 0 || throw(ArgumentError("The maximum number of iterations must be nonnegative, got $maxiter"))
    nominal_gain && !propagate_worst_case &&
        throw(ArgumentError("The options nominal_gain = true and propagate_worst_case = false cannot be combined."))
    WassersteinMeasurementModel(inner, ρ, inner.ny, inner.R2, Float64(tol), Int(maxiter), Int[], propagate_worst_case, nominal_gain)
end

"""
    KLMeasurementModel(inner, c)

Measurement model whose correction is the correction of `inner` (a [`LinearMeasurementModel`](@ref),
[`EKFMeasurementModel`](@ref) or [`UKFMeasurementModel`](@ref)) computed with the inflated
predicted covariance `V = (P⁻¹ - θI)⁻¹`, where `θ ∈ (0, 1/λmax(P))` solves
`KL(N(0, V) ‖ N(0, P)) = c`. In a filter, this is the robust filter of Levy and Nikoukhah (2013),
whose minimax problem concerns the one-step predictor of the state over all models within relative
entropy `c` per time step of the nominal one. Unlike Levy and Nikoukhah, the initial covariance is
inflated as well. Every correction inflates the stored covariance, so one correction per time step
is assumed. For EKF and UKF inner models, the correction is the corresponding approximation applied
to the inflated covariance. `ll` is the log-likelihood returned by the inner correction, computed
with the inflated covariance.

The filter must store the covariance of its estimate (square-root and ensemble filters are not
supported), smoothing does not account for the inflation, and the inflation factor is found by
bisection, so automatic differentiation with respect to `c` does not give correct derivatives.
"""
struct KLMeasurementModel{M <: AbstractMeasurementModel, T, RT} <: AbstractMeasurementModel
    inner::M
    c::T
    ny::Int
    R2::RT
end
function KLMeasurementModel(inner::AbstractMeasurementModel, c)
    check_robust_inner(inner, "KLMeasurementModel")
    c >= 0 || throw(ArgumentError("The relative-entropy radius c must be nonnegative, got $c"))
    KLMeasurementModel(inner, c, inner.ny, inner.R2)
end

const RobustModel = Union{WassersteinMeasurementModel, KLMeasurementModel}
isinplace(model::RobustModel) = isinplace(model.inner)
has_oop(model::RobustModel) = !isinplace(model.inner)
measurement(model::RobustModel) = measurement(model.inner)
# Other properties, e.g., the noise dimension `ne` of an augmented UKF model, are those of `inner`
Base.getproperty(model::RobustModel, s::Symbol) =
    s ∈ fieldnames(typeof(model)) ? getfield(model, s) : getproperty(getfield(model, :inner), s)
Base.propertynames(model::RobustModel, private::Bool = false) =
    (fieldnames(typeof(model))..., propertynames(getfield(model, :inner), private)...)

function correct!(kf::AbstractKalmanFilter, model::WassersteinMeasurementModel, u, y,
        p = parameters(kf), t::Real = index(kf) * kf.Ts; R2 = get_mat(model.R2, kf.x, u, p, t))
    check_covariance_form(kf, "WassersteinMeasurementModel")
    if iszero(model.ρ) # the nominal correction, which also covers a singular joint covariance
        push!(model.stats, 0)
        return merge(correct!(kf, model.inner, u, y, p, t; R2), (; converged = true, gap = 0.0))
    end
    x, P = kf.x, _dense_or_static(kf.R)
    ŷ, S, Pxy = output_moments(kf, model.inner, u, p, t, R2)
    S, Pxy = _dense_or_static(S), _dense_or_static(Pxy)
    Σ = vcat(hcat(P, Pxy), hcat(Pxy', S)) # hvcat would not preserve static arrays
    Sw, info = wasserstein_worst_case(Σ, _dimension(x), model.ρ; model.tol, model.maxiter)
    push!(model.stats, info.iterations)
    info.converged || @warn("The worst-case covariance of WassersteinMeasurementModel did not converge at time step $(index(kf)) (iterations: $(info.iterations), duality gap: $(info.gap)).", maxlog = 10)
    Kt = info.K'
    Sxx, Syx, Syy = _xx(Sw, Kt), _yx(Sw, Kt), _dense_or_static(_yy(Sw, Kt))
    Sᵪ = cholesky(Symmetric(Syy))
    K = model.nominal_gain ? Pxy / cholesky(Symmetric(S)) : info.K
    e = robust_innovation(model.inner, y, ŷ)
    Pnew = model.propagate_worst_case ? _wdr_sym(Sxx - info.K * Syx) : _wdr_sym(P - K * Pxy' - Pxy * K' + K * S * K')
    kf.x = _like(kf.x, x + K * e)
    kf.R = _like(kf.R, Pnew)
    ll = extended_logpdf(SimpleMvNormal(PDMat(Syy, Sᵪ)), e)
    (; ll, e, S = Syy, Sᵪ, K, info.converged, info.gap)
end

# Filters whose correct! methods would otherwise be ambiguous with those of the robust models
for M in (:WassersteinMeasurementModel, :KLMeasurementModel), F in (:SqKalmanFilter, :EnsembleKalmanFilter)
    @eval correct!(kf::$F, model::$M, u, y, p = parameters(kf), t::Real = index(kf) * kf.Ts; kwargs...) =
        check_covariance_form(kf, $(string(M)))
end

function kl_inflate(P, c)
    c <= 0 && return P
    λ, V = eigen(Symmetric(P))
    # KL(θ) = ½ Σᵢ [1/(1 - θλᵢ) - 1 + log(1 - θλᵢ)] is convex and increasing on [0, 1/λmax), with
    # KL'(θ) = ½ Σᵢ θλᵢ²/(1 - θλᵢ)²; safeguarded Newton iteration
    kl(θ) = sum(1 / (1 - θ * l) - 1 + log1p(-θ * l) for l in λ) / 2
    dkl(θ) = sum(θ * l^2 / (1 - θ * l)^2 for l in λ) / 2
    lo, hi = 0.0, 1 / λ[end]
    θ = sqrt(2c / sum(abs2, λ)) # root of the quadratic approximation KL ≈ θ²Σλᵢ²/4
    θ >= hi && (θ = hi / 2)
    for _ in 1:100
        f = kl(θ) - c
        abs(f) <= 1e-12 * c && break
        f < 0 ? (lo = θ) : (hi = θ)
        θn = θ - f / dkl(θ)
        θ = lo < θn < hi ? θn : (lo + hi) / 2
        hi - lo <= 1e-15 * hi && break
    end
    _wdr_sym(V * Diagonal(λ ./ (1 .- θ .* λ)) * V')
end

function correct!(kf::AbstractKalmanFilter, model::KLMeasurementModel, u, y,
        p = parameters(kf), t::Real = index(kf) * kf.Ts; R2 = get_mat(model.R2, kf.x, u, p, t))
    check_covariance_form(kf, "KLMeasurementModel")
    P = kf.R
    kf.R = _like(P, kl_inflate(_dense_or_static(P), model.c))
    try
        correct!(kf, model.inner, u, y, p, t; R2)
    catch
        kf.R = P # a failed correction leaves the predicted covariance unchanged
        rethrow()
    end
end

