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

Estimate the directions of the state space that enter discrete-time dynamics nonlinearly, and the significance of each direction, from Jacobians of the dynamics at sampled states. The result `V` can be used as the argument `V` of a [`DirectionalMUKF`](@ref).

# Arguments
- `Js`: A vector of Jacobians ``J_i`` of the dynamics, evaluated for the same `u, p, t` at states sampled from ``\\mathcal{N}(\\hat x, R)``. For several operating points, a vector of such vectors.
- `R`: Covariance matrix of the state estimate, or a vector with one covariance matrix for each operating point.
- `dynamics`: Discrete-time dynamics `f(x, u, p, t)`, or a function `f(x⁺, x, u, p, t)` that operates in-place. If the argument types of an in-place function are restricted, such that it is not recognized as in-place, provide an out-of-place wrapper. `N` states are sampled for each operating point, and the Jacobians are computed using ForwardDiff.
- `xs`, `us`: Vectors of state estimates and inputs that define the operating points, e.g., samples from the solution of another filter.
- `t`: Time, or a vector with the time of each operating point.
- `tol`: The smallest number of directions for which `neglected <= tol` is selected.
- `nxn`: Number of directions. Overrides `tol`.
- `P`: Covariance matrix that defines the relative weight of the components of the predicted state. The default is the mean of ``J_i R J_i^T``, computed for each operating point. Must be provided if this matrix is singular.

# Returns
- `V`: Matrix of size `nx × nxn`, normalized such that `V'*mean(R)*V = I`. The columns are sorted by decreasing significance.
- `λ`: All `nx` eigenvalues, in decreasing order, of the matrix
  ```math
  C = L^T \\, \\mathrm{E}[(J - \\bar J)^T P^{-1} (J - \\bar J)] L, \\qquad LL^T = R
  ```
- `neglected`: `neglected[r]` is the sum of `λ[r+1:end]` divided by the sum of `λ`. All elements are zero if the dynamics are affine. Variations of an element of the Jacobian that are of the same magnitude as rounding errors are neglected. One direction is then returned, since the filter requires at least one.

# Interpretation
Consider one operating point with a Gaussian state and dynamics that are continuous and piecewise differentiable, and let ``g`` denote the dynamics minus the affine function with the slope ``\\bar J = \\mathrm{E}[J]``. With exact expectations in ``C``, `sum(λ[r+1:end])` is an upper bound on the mean square, in the norm defined by ``P^{-1}``, of the part of ``g`` that is not a function of the `r` selected directions only (the Gaussian Poincaré inequality). The returned values are Monte Carlo estimates based on a finite number of samples, and are therefore not guaranteed bounds. In particular, they are unreliable if the number of samples is small compared to `nx`.

For several operating points, `λ` represents the average over the operating points. The bound applies to the average if all covariance matrices are equal, and is otherwise a heuristic measure.

If `sum(λ)` is much smaller than 1 with the default `P`, the nonlinearity is small, in the mean-square sense, compared to the predicted standard deviation. This refers to an approximation with the mean Jacobian ``\\bar J``. An [`ExtendedKalmanFilter`](@ref) uses the Jacobian at the mean of the state, which may differ considerably from ``\\bar J`` if the nonlinearity varies rapidly close to the mean.

The result is valid only for the operating points and the covariance matrices that are provided. A branch of a condition that is not active for any of the samples is not detected, nor is a discontinuity, which is not visible in the Jacobian. If the directions differ between operating points, more directions may be required than for each operating point separately.

With augmented dynamics, `Js` contains the Jacobians with respect to `[x; w]` and `R` is the covariance matrix of `[x; w]`.

See also [`nonlinear_directions`](@ref), which determines the directions from the structure of continuous-time dynamics.

# Example
```julia
sol = forward_trajectory(ekf, u, y)
inds = 100:20:length(u)
(; V, λ, neglected) = estimate_nonlinear_directions(dynamics, sol.xt[inds], u[inds], sol.Rt[inds]; t = sol.t[inds])
```
"""
function estimate_nonlinear_directions(Js::AbstractVector{<:AbstractVector{<:AbstractMatrix}}, R; tol::Real = 0.01, nxn::Union{Integer,Nothing} = nothing, P::Union{AbstractMatrix,Nothing} = nothing)
    isempty(Js) && throw(ArgumentError("At least one operating point is required."))
    all(J -> length(J) >= 2, Js) || throw(ArgumentError("At least two Jacobians are required for each operating point."))
    ny, nx = size(Js[1][1])
    all(J -> all(Ji -> size(Ji) == (ny, nx), J), Js) || throw(DimensionMismatch("All Jacobians must have the same size."))
    Rs = _covariance_vector(R, length(Js))
    all(Ri -> size(Ri) == (nx, nx), Rs) || throw(DimensionMismatch("The covariance matrices must have size ($nx, $nx)."))
    P === nothing || size(P) == (ny, ny) || throw(DimensionMismatch("P must have size ($ny, $ny)."))
    nxn === nothing || 1 <= nxn <= nx || throw(ArgumentError("nxn must be between 1 and $nx, got $nxn."))
    T = float(mapreduce(J -> mapreduce(eltype, promote_type, J), promote_type, Js))
    T = promote_type(T, mapreduce(eltype, promote_type, Rs), P === nothing ? T : eltype(P))
    Ls = [_covariance_factor(Matrix{T}(Ri), "R") for Ri in Rs]
    L = _covariance_factor(Matrix{T}(mean(Rs)), "R")
    LP = P === nothing ? nothing : _covariance_factor(Matrix{T}(P), "P")

    # C = E'E, where the matrix E is never squared, since this would reduce the numerical accuracy
    E = mapreduce(vcat, Js, Ls) do J, Li
        W = LP === nothing ? _predicted_factor(J, Li) : LP
        Δ = _jacobian_variation([Matrix{T}(Ji) for Ji in J], map(norm, eachrow(Li)))
        reduce(vcat, [W \ (Δi*L) for Δi in Δ]) ./ sqrt(T((length(J) - 1)*length(Js)))
    end
    # The rows of zeros ensure that all nx right singular vectors are computed
    F = svd([E; zeros(T, nx, nx)])
    λ = abs2.(F.S)
    σ = iszero(F.S[1]) ? F.S : F.S ./ F.S[1] # Normalized to avoid overflow in the sums
    # Without any variation, the dynamics are affine and no direction is significant
    neglected = iszero(σ[1]) ? zero(λ) : [sum(abs2, @view σ[r+1:end])/sum(abs2, σ) for r in 1:nx]
    r = nxn === nothing ? something(findfirst(<=(tol), neglected), nx) : nxn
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
        L = _covariance_factor(float(Matrix(Ri)), "R")
        [Matrix(ForwardDiff.jacobian(x -> f(x, u, p, ti), _perturb(x, L*randn(rng, length(x))))) for _ in 1:N]
    end
    estimate_nonlinear_directions(Js, Rs; kwargs...)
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
