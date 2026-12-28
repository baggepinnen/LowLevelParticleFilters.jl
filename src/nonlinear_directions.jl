"""
    nonlinear_directions(A, V, Ts; order = 1, rtol)

Directions of the state space that enter a discretization of the continuous-time dynamics
```math
\\dot x = A x + c(u, p, t) + B φ(V^T x, u, p, t)
```
nonlinearly, for use as the argument `V` of a [`DirectionalMUKF`](@ref) whose dynamics are discretized by an accurate method, such as `SeeToDee.Rk4`, with sample interval `Ts`.

The state at the end of the sample interval depends nonlinearly on the initial state ``x`` only through ``V^T e^{As} x, 0 ≤ s ≤ T_s``. This function returns a basis of the span of ``e^{A^T s_i} V``, where ``s_i`` are the `order` Gauss-Legendre nodes of the interval.

- `order = 1` returns `exp(A'Ts/2)*V`, with the same number of columns as `V`. These are the directions of `SeeToDee.StrangSplitting`.
- `order > 1` returns a matrix with orthonormal columns, at most `order*size(V, 2)`. Directions with singular values smaller than `rtol` times the largest singular value are omitted.

The neglected part of the variation of the Jacobian of the discrete-time dynamics, relative to the complete variation, is proportional to `Ts^(2order)` for small `Ts`. For comparison, it is proportional to `Ts` if the matrix `V` of the continuous-time dynamics is used without modification.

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
    At = Matrix(transpose(A))
    Vm = V isa AbstractVector ? reshape(collect(V), :, 1) : Matrix(V)
    order == 1 && return exp(At*(Ts/2))*Vm
    # Gauss-Legendre nodes, mapped from [-1, 1] to [0, Ts]
    nodes = eigvals(SymTridiagonal(zeros(order), [k/sqrt(4k^2 - 1) for k in 1:order-1]))
    M = reduce(hcat, [exp(At*(Ts*(1 + s)/2))*Vm for s in nodes])
    F = svd(M)
    tol = rtol === nothing ? maximum(size(M))*eps(eltype(F.S)) : rtol
    F.U[:, 1:max(1, count(>(tol*F.S[1]), F.S))]
end

"""
    (; V, λ, neglected) = estimate_nonlinear_directions(Js, R; tol = 0.01, nxn = nothing, P = nothing)
    (; V, λ, neglected) = estimate_nonlinear_directions(dynamics, xs, us, R; p = NullParameters(), t = 0, N = 100, rng = Random.default_rng(), kwargs...)

Estimate the directions of the state space that enter discrete-time dynamics nonlinearly, and the significance of each direction, from Jacobians of the dynamics at sampled states. The result `V` can be used as the argument `V` of a [`DirectionalMUKF`](@ref).

# Arguments
- `Js`: A vector of Jacobians ``J_i`` of the dynamics, evaluated for the same `u, p, t` at states sampled from ``\\mathcal{N}(\\hat x, R)``. For several operating points, a vector of such vectors.
- `R`: Covariance matrix of the state estimate, or a vector with one covariance matrix for each operating point.
- `dynamics`: Discrete-time dynamics `f(x, u, p, t)`. `N` states are sampled for each operating point, and the Jacobians are computed using ForwardDiff.
- `xs`, `us`: Vectors of state estimates and inputs that define the operating points, e.g., samples from the solution of another filter.
- `t`: Time, or a vector with the time of each operating point.
- `tol`: The smallest number of directions for which `neglected <= tol` is selected.
- `nxn`: Number of directions. Overrides `tol`.
- `P`: Covariance matrix that defines the relative weight of the components of the predicted state. The default is the mean of ``J_i R J_i^T`` for each operating point. Must be provided if this matrix is singular.

# Returns
- `V`: Matrix of size `nx × nxn`, normalized such that `V'*mean(R)*V = I`. The columns are sorted by decreasing significance.
- `λ`: All `nx` eigenvalues, in decreasing order, of the matrix
  ```math
  C = L^T \\, \\mathrm{E}[(J - \\bar J)^T P^{-1} (J - \\bar J)] L, \\qquad LL^T = R
  ```
- `neglected`: `neglected[r]` is the sum of `λ[r+1:end]` divided by the sum of `λ`. All elements are zero if the variation of the Jacobian is of the same magnitude as rounding errors, i.e., if the dynamics are affine. One direction is then returned, since the filter requires at least one.

# Interpretation
If the state is Gaussian and `r` directions are used, `sum(λ[r+1:end])` is an upper bound on the mean square, in the norm defined by ``P^{-1}``, of the part of the dynamics that is neither affine in the state nor a function of the selected directions only. For several operating points, the bound applies to the average over the operating points, provided that all covariance matrices are equal; otherwise it is approximate. If `sum(λ)` is much smaller than 1, the nonlinearity is small compared to the predicted standard deviation, and an [`ExtendedKalmanFilter`](@ref) is likely sufficient.

The result is valid only for the operating points and the covariance matrices that are provided. A branch of a condition that is not active for any of the samples is not detected, nor is a discontinuity, which is not visible in the Jacobian. If the directions differ between operating points, more directions are required than for each operating point separately.

With augmented dynamics, `Js` contains the Jacobians with respect to `[x; w]` and `R` is the covariance matrix of `[x; w]`.

See also [`nonlinear_directions`](@ref), which determines the directions from the structure of continuous-time dynamics.

# Example
```julia
sol = forward_trajectory(ekf, u, y)
inds = 100:20:length(u)
(; V, λ, neglected) = estimate_nonlinear_directions(dynamics, sol.xt[inds], u[inds], sol.Rt[inds])
```
"""
function estimate_nonlinear_directions(Js::AbstractVector{<:AbstractVector{<:AbstractMatrix}}, R; tol::Real = 0.01, nxn::Union{Integer,Nothing} = nothing, P::Union{AbstractMatrix,Nothing} = nothing)
    isempty(Js) && throw(ArgumentError("At least one operating point is required."))
    all(J -> length(J) >= 2, Js) || throw(ArgumentError("At least two Jacobians are required for each operating point."))
    nx = size(Js[1][1], 2)
    Rs = R isa AbstractMatrix ? fill(R, length(Js)) : R
    length(Rs) == length(Js) || throw(DimensionMismatch("The number of covariance matrices, $(length(Rs)), differs from the number of operating points, $(length(Js))."))
    all(Ri -> size(Ri) == (nx, nx), Rs) || throw(DimensionMismatch("The covariance matrices must have size ($nx, $nx)."))
    nxn === nothing || 1 <= nxn <= nx || throw(ArgumentError("nxn must be between 1 and $nx, got $nxn."))
    gain = 0.0 # Mean square of the linear part in the same norm, a reference for rounding errors
    D = mean(zip(Js, Rs)) do (J, Ri)
        J̄ = Matrix(mean(J))
        Pi = P === nothing ? mean(Ji*Ri*Ji' for Ji in J) : P
        F = cholesky(Symmetric(Matrix(Pi)); check = false)
        issuccess(F) || throw(ArgumentError("The covariance matrix of the predicted state is not positive definite. Provide the keyword argument P, e.g., with the covariance of the dynamics noise added."))
        gain += tr(F \ Matrix(J̄*Ri*J̄'))/length(Js)
        sum(J) do Ji
            E = F.L \ (Ji - J̄)
            E'E
        end ./ (length(J) - 1)
    end
    L = cholesky(Symmetric(Matrix(mean(Rs)))).L
    e = eigen(Symmetric(L'*D*L))
    λ = max.(reverse(e.values), 0)
    U = reverse(e.vectors, dims = 2)
    total = sum(λ)
    # If the Jacobian varies due to rounding errors only, the dynamics are affine and no direction is significant
    neglected = total <= eps(eltype(λ))*gain ? zero(λ) : [sum(@view λ[r+1:end])/total for r in 1:nx]
    r = nxn === nothing ? something(findfirst(<=(tol), neglected), nx) : nxn
    (; V = L' \ U[:, 1:r], λ, neglected)
end

estimate_nonlinear_directions(Js::AbstractVector{<:AbstractMatrix}, R::AbstractMatrix; kwargs...) = estimate_nonlinear_directions([Js], R; kwargs...)

function estimate_nonlinear_directions(dynamics, xs::AbstractVector, us::AbstractVector, R; p = NullParameters(), t = 0, N::Integer = 100, rng::AbstractRNG = Random.default_rng(), kwargs...)
    n = length(xs)
    length(us) == n || throw(DimensionMismatch("xs and us must have the same length, got $n and $(length(us))."))
    Rs = R isa AbstractMatrix ? fill(R, n) : R
    ts = t isa Number ? fill(t, n) : t
    length(Rs) == length(ts) == n || throw(DimensionMismatch("R and t must be constant or have the same length as xs, $n."))
    Js = map(xs, us, Rs, ts) do x, u, Ri, ti
        L = cholesky(Symmetric(Matrix(Ri))).L
        map(1:N) do _
            xi = oftype(float(x), x + L*randn(rng, length(x)))
            Matrix(ForwardDiff.jacobian(x -> dynamics(x, u, p, ti), xi))
        end
    end
    estimate_nonlinear_directions(Js, Rs; kwargs...)
end
