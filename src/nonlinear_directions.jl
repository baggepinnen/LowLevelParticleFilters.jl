"""
    nonlinear_directions(A, V, Ts; order = 1, rtol)

Directions of the state space that enter a discretization of the continuous-time dynamics
```math
\\dot x = A x + c(u, p, t) + B φ(V^T x, u, p, t)
```
nonlinearly, to a good approximation, for use as the argument `V` of a [`DirectionalMUKF`](@ref) whose dynamics are discretized by an accurate method, such as `SeeToDee.Rk4`, with sample interval `Ts`.

The state at the end of the sample interval depends nonlinearly on the initial state ``x`` only through ``V^T e^{As} x, 0 ≤ s ≤ T_s``. This function returns a basis of the span of ``e^{A^T s_i} V``, where ``s_i`` are the `order` Gauss-Legendre nodes of the interval.

- `order = 1` returns `exp(A'Ts/2)*V`, with the same number of columns as `V`. These are the directions of `SeeToDee.StrangSplitting`.
- `order > 1` returns a matrix with orthonormal columns, at most `order*size(V, 2)`. Directions with singular values smaller than `rtol` times the largest singular value are omitted. The columns of `V` are normalized before this comparison.

The error of the approximation is the part of the variation of the Jacobian of the discrete-time dynamics, over different states, that is not represented by the returned directions, relative to the complete variation. For the exact solution of the differential equation, smooth ``φ``, constant `A`, a complete variation proportional to `Ts`, and if no directions are omitted due to `rtol`, the error is in general proportional to `Ts^(2order)` for small `Ts`. For comparison, it is proportional to `Ts` if the matrix `V` of the continuous-time dynamics is used without modification. The error of an integrator of order `m` adds a term proportional to `Ts^m`. For `SeeToDee.Rk4`, the rate is thus in general not improved by an `order` larger than 2.

The approximation requires that `Ts` is small compared to the time constants of the dynamics, and the function does not take into account the magnitude of the nonlinearity or the uncertainty of the state. Use [`estimate_nonlinear_directions`](@ref) to verify the result. If ``φ`` has a large slope, a more suitable matrix `A` is the Jacobian of the complete continuous-time dynamics at a representative state. This modification does not change the subspace spanned by ``e^{A^T s} V, 0 ≤ s ≤ T_s``, but does change the approximation.

# Example
```julia
Vd = nonlinear_directions(A, V, Ts)
kf = DirectionalMUKF(; dynamics = SeeToDee.Rk4(dynamics, Ts), V = Vd, Ts, measurement_model, R1, d0, nu)
```
"""
function nonlinear_directions(A::AbstractMatrix, V::AbstractVecOrMat, Ts::Real; order::Integer = 1, rtol::Union{Real,Nothing} = nothing)
    nx = LinearAlgebra.checksquare(A)
    size(V, 1) == nx || throw(DimensionMismatch("V must have $nx rows, got $(size(V, 1))."))
    order >= 1 || throw(ArgumentError("order must be at least 1, got $order."))
    T = float(promote_type(eltype(A), eltype(V), typeof(Ts)))
    At = Matrix{T}(transpose(A))
    Vm = Matrix{T}(reshape(collect(V), nx, :))
    scale = reshape(map(norm, eachcol(Vm)), 1, :)
    size(Vm, 2) >= 1 && all(>(0), scale) && rank(Vm ./ scale) == size(Vm, 2) || throw(ArgumentError("V must have at least one column, and the columns must be linearly independent."))
    order == 1 && return exp(At*T(Ts/2))*Vm
    # Gauss-Legendre nodes, mapped from [-1, 1] to [0, Ts]
    nodes = eigvals(SymTridiagonal(zeros(order), [k/sqrt(4k^2 - 1) for k in 1:order-1]))
    M = reduce(hcat, [exp(At*T(Ts*(1 + s)/2))*(Vm ./ scale) for s in nodes])
    F = svd(M)
    tol = rtol === nothing ? maximum(size(M))*eps(T) : T(rtol)
    F.U[:, 1:max(1, count(>(tol*F.S[1]), F.S))]
end

"""
    (; V, λ, neglected) = estimate_nonlinear_directions(Js, R; tol = 0.01, nxn = nothing, P = nothing)
    (; V, λ, neglected) = estimate_nonlinear_directions(dynamics, xs, us, R; p = NullParameters(), t = 0, N = 100, rng = Random.default_rng(), kwargs...)
    (; V, λ, neglected) = estimate_nonlinear_directions(sol::KalmanFilteringSolution; inds, p = parameters(sol.f), N = 100, rng = Random.default_rng(), kwargs...)

Estimate the directions of the state space that enter discrete-time dynamics nonlinearly, and the significance of each direction, from Jacobians of the dynamics at sampled states. The result `V` can be used as the argument `V` of a [`DirectionalMUKF`](@ref).

# Arguments
- `Js`: A vector of Jacobians ``J_i`` of the dynamics, evaluated for the same `u, p, t` at states sampled from ``\\mathcal{N}(\\hat x, R)``. For several operating points, a vector of such vectors.
- `R`: Covariance matrix of the state estimate, or a vector with one covariance matrix for each operating point.
- `dynamics`: Discrete-time dynamics `f(x, u, p, t)`, or a function `f(x⁺, x, u, p, t)` that operates in-place. If the argument types of an in-place function are restricted, such that it is not recognized as in-place, provide an out-of-place wrapper. `N` states are sampled for each operating point, and the Jacobians are computed using ForwardDiff.
- `xs`, `us`: Vectors of state estimates and inputs that define the operating points, e.g., samples from the solution of another filter.
- `t`: Time, or a vector with the time of each operating point.
- `sol`: The solution from [`forward_trajectory`](@ref) with an [`ExtendedKalmanFilter`](@ref), [`SqExtendedKalmanFilter`](@ref), [`UnscentedKalmanFilter`](@ref) or [`DirectionalMUKF`](@ref). The dynamics, state estimates, inputs, times and covariance matrices are obtained from the solution. If the dynamics are augmented with a noise input `w`, the directions refer to `[x; w]`.
- `inds`: Time indices of the solution that are used as operating points. The default is at most 100 indices, distributed evenly over the solution. The last time step cannot be used. Exclude the initial transient if the covariance is much larger there than during the remaining time.
- `tol`: Tolerance for the automatic selection of the number of directions. The smallest number `r` for which `neglected[r] <= tol` is used. With the default value, the omitted directions thus represent at most 1 % of the sum of `λ`.
- `nxn`: Number of directions. If provided, `tol` is not used.
- `P`: Covariance matrix, or a vector with one matrix for each operating point, that defines the relative weight of the components of the predicted state. The default is the mean of ``J_i R J_i^T``, computed for each operating point. Must be provided if this matrix is singular. If a solution `sol` is provided, the default is the covariance matrix of the predicted state in the solution, which includes the dynamics noise.

# Returns
- `V`: Matrix of size `nx × nxn`, normalized such that `V'*mean(R)*V = I`. The columns are sorted by decreasing significance.
- `λ`: The significance of each of the `nx` possible directions, in decreasing order. These are the eigenvalues of the matrix `C` defined below.
- `neglected`: `neglected[r]` is the sum of `λ[r+1:end]` divided by the sum of `λ`, i.e., the part of the nonlinearity that is neglected if `r` directions are used.

If the dynamics are affine in the state, `λ` and `neglected` are zero and `V` has no columns, unless `nxn` is provided. A [`DirectionalMUKF`](@ref) is not applicable in this case. Use a [`KalmanFilter`](@ref), or an [`ExtendedKalmanFilter`](@ref), which is equivalent for affine dynamics and accepts the dynamics as a function. Variations of the Jacobian that are of the same magnitude as rounding errors are neglected.

# The matrix `C`
```math
C = L^T \\, \\mathrm{E}[(J - \\bar J)^T P^{-1} (J - \\bar J)] L, \\qquad LL^T = R, \\qquad \\bar J = \\mathrm{E}[J]
```
The Jacobian ``J`` maps a small deviation of the state to a deviation of the predicted state. If the dynamics are affine, ``J`` is constant and ``C = 0``. The deviation ``J - \\bar J`` represents how this map varies with the state within the uncertainty of the state estimate, i.e., the nonlinearity. The factors ``L`` and ``P^{-1}`` express the deviations relative to the uncertainty of the state estimate and of the predicted state, respectively, which makes ``C`` independent of the units of the state variables.

For a unit vector ``v``, ``v^T C v`` is the mean square of the variation of the predicted state per standard deviation of the state along ``Lv``, in units of the predicted standard deviation. The eigenvectors with the largest eigenvalues are thus the directions along which the nonlinearity is most significant, and directions with a zero eigenvalue enter the dynamics linearly.

# Interpretation
Consider one operating point with a Gaussian state and dynamics that are continuous and piecewise differentiable, and let ``g`` denote the dynamics minus the affine function with the slope ``\\bar J``. With exact expectations in ``C``, `sum(λ[r+1:end])` is an upper bound on the mean square, in the norm defined by ``P^{-1}``, of the part of ``g`` that is not a function of the `r` selected directions only (the Gaussian Poincaré inequality). The returned values are Monte Carlo estimates based on a finite number of samples, and are therefore not guaranteed bounds. In particular, they are unreliable if the number of samples is small compared to `nx`.

For several operating points, `λ` represents the average over the operating points. The bound applies to the average if all covariance matrices are equal, and is otherwise a heuristic measure.

With the default `P`, `sum(λ)` indicates which filter is suitable:
- If `sum(λ)` is much smaller than 1, the nonlinearity is small compared to the predicted standard deviation. Sigma points are then unlikely to improve the estimate, and an [`ExtendedKalmanFilter`](@ref) is preferable, since its computational cost is lower. An exception is a nonlinearity that varies rapidly close to the state estimate: the EKF uses the Jacobian at the estimate, which may then differ considerably from ``\\bar J``.
- Otherwise, the nonlinearity is significant, and a [`DirectionalMUKF`](@ref) with the returned directions is likely more accurate than an EKF. If the number of directions is close to `nx`, an [`UnscentedKalmanFilter`](@ref) is an alternative.

The result is valid only for the operating points and the covariance matrices that are provided. A branch of a condition that is not active for any of the samples is not detected, nor is a discontinuity, which is not visible in the Jacobian. If the directions differ between operating points, more directions may be required than for each operating point separately.

With augmented dynamics, `Js` contains the Jacobians with respect to `[x; w]` and `R` is the covariance matrix of `[x; w]`.

See also [`nonlinear_directions`](@ref), which determines the directions from the structure of continuous-time dynamics.

# Example
```julia
sol = forward_trajectory(ekf, u, y)
(; V, λ, neglected) = estimate_nonlinear_directions(sol; inds = 100:20:length(u)-1)
```
"""
function estimate_nonlinear_directions(Js::AbstractVector{<:AbstractVector{<:AbstractMatrix}}, R; tol::Real = 0.01, nxn::Union{Integer,Nothing} = nothing, P = nothing)
    isempty(Js) && throw(ArgumentError("At least one operating point is required."))
    all(J -> length(J) >= 2, Js) || throw(ArgumentError("At least two Jacobians are required for each operating point."))
    ny, nx = size(Js[1][1])
    all(J -> all(Ji -> size(Ji) == (ny, nx), J), Js) || throw(DimensionMismatch("All Jacobians must have the same size."))
    Rs = _covariance_vector(R, length(Js))
    all(Ri -> size(Ri) == (nx, nx), Rs) || throw(DimensionMismatch("The covariance matrices must have size ($nx, $nx)."))
    Ps = P === nothing ? fill(nothing, length(Js)) : _covariance_vector(P, length(Js))
    P === nothing || all(Pi -> size(Pi) == (ny, ny), Ps) || throw(DimensionMismatch("P must have size ($ny, $ny)."))
    nxn === nothing || 1 <= nxn <= nx || throw(ArgumentError("nxn must be between 1 and $nx, got $nxn."))
    T = float(mapreduce(J -> mapreduce(eltype, promote_type, J), promote_type, Js))
    T = promote_type(T, mapreduce(eltype, promote_type, Rs), P === nothing ? T : mapreduce(eltype, promote_type, Ps))
    Ls = [_covariance_factor(Matrix{T}(Ri), "R") for Ri in Rs]
    L = _covariance_factor(Matrix{T}(mean(Rs)), "R")

    # C = E'E, where the matrix E is never squared, since this would reduce the numerical accuracy
    E = mapreduce(vcat, Js, Ls, Ps) do J, Li, Pi
        W = Pi === nothing ? _predicted_factor(J, Li) : _covariance_factor(Matrix{T}(Pi), "P")
        Δ = _jacobian_variation([Matrix{T}(Ji) for Ji in J], map(norm, eachrow(Li)))
        reduce(vcat, [W \ (Δi*L) for Δi in Δ]) ./ sqrt(T((length(J) - 1)*length(Js)))
    end
    # The rows of zeros ensure that all nx right singular vectors are computed
    F = svd([E; zeros(T, nx, nx)])
    λ = abs2.(F.S)
    σ = iszero(F.S[1]) ? F.S : F.S ./ F.S[1] # Normalized to avoid overflow in the sums
    # Without any variation, the dynamics are affine and no direction is significant
    neglected = iszero(σ[1]) ? zero(λ) : [sum(abs2, @view σ[r+1:end])/sum(abs2, σ) for r in 1:nx]
    r = if nxn !== nothing
        Int(nxn)
    elseif iszero(σ[1])
        0
    else
        something(findfirst(<=(tol), neglected), nx)
    end
    (; V = L' \ F.V[:, 1:r], λ, neglected)
end

estimate_nonlinear_directions(Js::AbstractVector{<:AbstractMatrix}, R::AbstractMatrix; kwargs...) = estimate_nonlinear_directions([Js], R; kwargs...)

function estimate_nonlinear_directions(dynamics, xs::AbstractVector, us::AbstractVector, R; p = NullParameters(), t = 0, N::Integer = 100, rng::AbstractRNG = Random.default_rng(), kwargs...)
    n = length(xs)
    n >= 1 || throw(ArgumentError("At least one operating point is required."))
    N >= 2 || throw(ArgumentError("N must be at least 2, got $N."))
    length(us) == n || throw(DimensionMismatch("xs and us must have the same length, got $n and $(length(us))."))
    Rs = _covariance_vector(R, n)
    ts = t isa Number ? fill(t, n) : t
    length(ts) == n || throw(DimensionMismatch("t must be a number or have the same length as xs, $n."))
    f = _oop(Val(_only_ip(dynamics)), dynamics, length(xs[1]))
    Js = map(xs, us, Rs, ts) do x, u, Ri, ti
        _sample_jacobians(x -> f(x, u, p, ti), x, Ri, N, rng)
    end
    estimate_nonlinear_directions(Js, Rs; kwargs...)
end

function estimate_nonlinear_directions(sol::KalmanFilteringSolution; inds = _default_inds(length(sol.xt)), p = parameters(sol.f), N::Integer = 100, rng::AbstractRNG = Random.default_rng(), P = [_full_covariance(sol.R[i+1]) for i in _check_inds(inds, length(sol.xt))], kwargs...)
    _check_inds(inds, length(sol.xt))
    N >= 2 || throw(ArgumentError("N must be at least 2, got $N."))
    kf = sol.f
    IPD, AUGD = _dynamics_type(kf)
    f = _oop(IPD, kf.dynamics, length(sol.xt[1]))
    samples = map(i -> _sample_operating_point(AUGD, f, kf, sol.xt[i], _full_covariance(sol.Rt[i]), sol.u[i], p, sol.t[i], N, rng), inds)
    estimate_nonlinear_directions(first.(samples), last.(samples); P, kwargs...)
end

# Jacobians at samples of the state, or of [x; w] if the dynamics have a noise input, and the covariance matrix of the samples.
# The two cases are separate methods, such that only the form of the dynamics that the filter uses is compiled
_sample_operating_point(::Val{false}, f::F, kf, x, R, u, p, t, N, rng) where F = _sample_jacobians(x -> f(x, u, p, t), x, R, N, rng), R
function _sample_operating_point(::Val{true}, f::F, kf, x, R, u, p, t, N, rng) where F
    Rw = get_mat(kf.R1, x, u, p, t)
    w0 = zero(SVector{size(Rw, 1),eltype(x)})
    Rz = [Matrix(R) zeros(length(x), length(w0)); zeros(length(w0), length(x)) Matrix(Rw)]
    _sample_jacobians(z -> _call_augmented(f, z, x, w0, u, p, t), [x; w0], Rz, N, rng), Rz
end

_default_inds(T) = T < 2 ? (1:T) : unique(round.(Int, range(1, T - 1, length = min(T - 1, 100))))
function _check_inds(inds, T)
    !isempty(inds) && all(i -> 1 <= i <= T - 1, inds) || throw(ArgumentError("inds must be a nonempty collection of indices between 1 and $(T - 1), since the last time step has no prediction."))
    inds
end

# Whether the dynamics operate in-place, and whether they have a noise input
_dynamics_type(::AbstractExtendedKalmanFilter{IPD}) where IPD = Val(IPD), Val(false)
_dynamics_type(::UnscentedKalmanFilter{IPD,<:Any,AUGD}) where {IPD,AUGD} = Val(IPD), Val(AUGD)
_dynamics_type(::DirectionalMUKF{IPD,AUGD}) where {IPD,AUGD} = Val(IPD), Val(AUGD)
_dynamics_type(kf) = throw(ArgumentError("Solutions from filters of type $(nameof(typeof(kf))) are not supported. Provide the dynamics, state estimates, inputs and covariance matrices as separate arguments."))

# Filters on square-root form store the upper triangular Cholesky factor
_full_covariance(R) = R
_full_covariance(R::UpperTriangular) = R'R

# Jacobians of f at N states sampled from a Gaussian distribution with mean x and covariance R
function _sample_jacobians(f::F, x, R, N, rng) where F
    L = _covariance_factor(float(Matrix(R)), "R")
    [Matrix(ForwardDiff.jacobian(f, _perturb(x, L*randn(rng, length(x))))) for _ in 1:N]
end

# The result has the floating-point type of x, and is a static array if x is
_perturb(x::StaticArray, δ) = (x = float.(x); x + oftype(x, δ))
_perturb(x, δ) = (x = float.(x); x .+= δ; x)

_covariance_vector(R::AbstractMatrix, n) = fill(R, n)
function _covariance_vector(R, n)
    length(R) == n || throw(DimensionMismatch("The number of covariance matrices, $(length(R)), differs from the number of operating points, $n."))
    R
end

# Deviations from the mean Jacobian. Elements for which the variation is of the same magnitude as rounding errors are set to
# zero. The reference is the largest element of the same row, where each column is scaled by the standard deviation d of the
# corresponding state variable, which makes the comparison independent of units and of the number of state variables
function _jacobian_variation(Js, d)
    # Differences to the first Jacobian are free from rounding errors if the Jacobian is constant
    Δ = [J - Js[1] for J in Js]
    largest(M) = mapreduce(A -> abs.(A), (A, B) -> max.(A, B), M) .* d'
    significant = largest(Δ) .> 10*eps(eltype(d)) .* maximum(largest(Js); dims = 2)
    Δ̄ = mean(Δ)
    [(Δi - Δ̄) .* significant for Δi in Δ]
end

function _covariance_factor(R, name)
    isapprox(R, R') || throw(ArgumentError("The covariance matrix $name is not symmetric."))
    F = cholesky(Symmetric(R); check = false)
    issuccess(F) || throw(ArgumentError("The covariance matrix $name is not positive definite."))
    F.L
end

# Matrix W such that W*W' = mean(J*L*L'*J' for J in Js), computed without products of J by its transpose
function _predicted_factor(Js, L)
    K = reduce(hcat, [J*L for J in Js]) ./ sqrt(eltype(L)(length(Js)))
    # The scaling makes the test for singularity independent of the units of the state variables
    s = map(norm, eachrow(K))
    if all(>(0), s) && size(K, 2) >= size(K, 1)
        Rq = qr(Matrix((K ./ s)')).R
        σ = svdvals(Rq)
        σ[end] > 10*size(K, 1)*eps(eltype(σ))*σ[1] && return LowerTriangular(s .* Matrix(Rq'))
    end
    throw(ArgumentError("The covariance matrix of the predicted state is singular. Provide the keyword argument P, e.g., with the covariance of the dynamics noise added."))
end
