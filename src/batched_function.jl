"""
    BatchedFunction(batch, [single])

A dynamics or measurement function that is evaluated at all sigma points or particles in one call. This can improve the performance if calculations are shared between the points, or if the function is implemented with, e.g., matrix products or SIMD instructions. A `BatchedFunction` can be used as
- the dynamics and the measurement function of an [`UnscentedKalmanFilter`](@ref), including augmented functions, and the measurement function of a [`UKFMeasurementModel`](@ref),
- the dynamics of a [`DirectionalMUKF`](@ref), the function `d` of a [`PartiallyLinearDynamics`](@ref) and the measurement function of a [`DirectionalMeasurementModel`](@ref),
- the dynamics and the measurement function of a [`ParticleFilter`](@ref), and the dynamics of an [`AdvancedParticleFilter`](@ref). The measurement likelihood of the latter is evaluated once per particle.

The object is callable as an out-of-place function of a single state vector. Other filters, as well as smoothing and simulation, accept it as well, and evaluate the function once per point.

# Arguments
- `batch`: A function `batch(X, u, p, t) -> Y`, where `X` is a matrix with one point (sigma point or particle) of the full state in each column, and column `i` of the matrix `Y` is the function value for column `i` of `X`. The input `u`, the parameters `p` and the time `t` are the same for all columns. Functions with a noise input have the signature `batch(X, u, p, t, W)`, where the columns of `W` are the corresponding values of the noise. The dynamics of an [`AdvancedParticleFilter`](@ref) have the signature `batch(X, u, p, t, noise = false)`, where `noise` is a Boolean as for the function of a single state vector, and independent noise must be added to each column.
- `single`: The corresponding function of a single state vector, `single(x, u, p, t) -> y`, with an additional argument for the noise if applicable. It is used where only one state vector is considered, e.g., for the Jacobian computed with ForwardDiff and by [`simulate`](@ref). If omitted, `batch` is called with matrices with a single column, and must thus support this in addition to one column per point.

If the mean and the covariance of the state and the noise covariance are static arrays, the sigma points `X` and `W` are of type `SMatrix`, and `batch` should return an `SMatrix`. For particle filters, `X` is a matrix of dynamic size, which may share memory with the state of the filter. The arguments must not be modified, and `Y` must not share memory with them.

If a particle filter is created with `threads = true`, the evaluation of a `BatchedFunction` is not divided between threads by the filter.

# Example
```julia
# Nonlinear function x -> [sin(x[1] + x[2])]
d = BatchedFunction((X, u, p, t) -> sin.(X[SA[1], :] .+ X[SA[2], :]))
```
For an `SMatrix` `X`, indexing with the static array `SA[1]` results in an `SMatrix` with one row, while `X[1:1, :]` is a `Matrix`, which causes allocations.

# Performance
A function `batch` that calls a function of a single state vector for each column of `X` has the same cost as one call per point. The execution time is reduced if the calculations are vectorized over the points, i.e., if each state variable is represented by a vector with one element per point (a row of `X`). The improvement is largest for functions with a long sequence of scalar operations, e.g., dynamics with many integration steps or controller updates per sample interval. Functions that are inexpensive or already vectorized for a single point may not improve at all. Conditions that depend on the state are written with `ifelse` rather than branches.

With broadcasting, the same code can be used for a single point and for all points:
```julia
# Double integrator with a saturated state feedback, many controller updates per sample interval
function substeps(x, v, u)
    h = 0.01
    for _ in 1:100
        a = @. clamp(u[1] - x - 2v, -1, 1)
        v = @. v + h*a
        x = @. x + h*v
    end
    x, v
end
single(x, u, p, t) = SVector(substeps(x[1], x[2], u))         # Scalar state variables
function batch(X, u, p, t)
    x, v = substeps(X[1, :], X[2, :], u)                      # One vector per state variable
    [x'; v']
end
dynamics = BatchedFunction(batch, single)
```
"""
struct BatchedFunction{BT,ST} <: Function
    batch::BT
    single::ST
end
BatchedFunction(batch) = BatchedFunction(batch, nothing)
has_ip(::BatchedFunction) = false
has_oop(::BatchedFunction) = true

_single_column(x::StaticVector{n}) where n = SMatrix{n,1}(x)
_single_column(x) = reshape(x, :, 1)
_single_column(noise::Bool) = noise # Argument of the functions of an AdvancedParticleFilter
# A function with a single output may return the adjoint of a static vector, which is not a StaticMatrix
_static_matrix(Y) = Y
_static_matrix(Y::Union{Adjoint{<:Any,<:StaticVector{N}}, Transpose{<:Any,<:StaticVector{N}}}) where N = SMatrix{1,N}(Y)
(f::BatchedFunction)(x, u, p, t) = f.single(x, u, p, t)
(f::BatchedFunction)(x, u, p, t, w) = f.single(x, u, p, t, w)
(f::BatchedFunction{<:Any,Nothing})(x, u, p, t) = _call_batch(f, _single_column(x), u, p, t)[:, 1]
(f::BatchedFunction{<:Any,Nothing})(x, u, p, t, w) = _call_batch(f, _single_column(x), u, p, t, _single_column(w))[:, 1]

function _call_batch(f::BatchedFunction, X, u, p, t, W...)
    Y = f.batch(X, u, p, t, W...)
    Y isa AbstractMatrix && size(Y, 2) == size(X, 2) || throw(DimensionMismatch("The function `batch` of a BatchedFunction must return a matrix with one column for each column of X ($(size(X, 2))), got $(summary(Y))."))
    _static_matrix(Y)
end

# Points as the columns of a matrix. The matrix shares memory with a vector of static vectors
_point_matrix(xs::Vector{SVector{n,T}}) where {n,T} = isbitstype(T) ? reshape(reinterpret(T, xs), n, length(xs)) : reduce(hcat, xs)
_point_matrix(xs) = reduce(hcat, xs)

# The 2n + 1 sigma points of dimension n as a static matrix
function _sigma_point_matrix(xs::Vector{SVector{n,T}}) where {n,T}
    N = 2n + 1
    isbitstype(T) && length(xs) == N ? reinterpret(SMatrix{n,N,T,n*N}, xs)[1] : SMatrix{n,N,T}(reduce(hcat, xs))
end
_sigma_point_matrix(xs) = reduce(hcat, xs)

_check_rows(Y, n) = size(Y, 1) == n || throw(DimensionMismatch("The function `batch` of a BatchedFunction must return a matrix with $n rows, got $(summary(Y))."))

# Column i of Y, as a static vector if the prototype is static, and as a number if the prototype is a number
_column_like(::SVector{n}, Y, i) where n = SVector(ntuple(k -> Y[k, i], Val(n)))
_column_like(::Number, Y, i) = Y[1, i]
_column_like(_, Y, i) = Y[:, i]

# out[i] = f(X[:, i], args...)
function _evaluate_batch!(out::Vector{SVector{n,T}}, f::BatchedFunction, X, args...) where {n,T}
    Y = _call_batch(f, X, args...)
    _check_rows(Y, n)
    for i in eachindex(out)
        out[i] = SVector{n,T}(ntuple(k -> Y[k, i], Val(n)))
    end
    out
end
function _evaluate_batch!(out, f::BatchedFunction, X, args...)
    Y = _call_batch(f, X, args...)
    for i in eachindex(out)
        out[i] = Y[:, i]
    end
    out
end

# Propagate the particles in the columns of X with additive noise from the density d
function _propagate_batch!(pf, X, u, p, t, d)
    x = pf.state.x
    VecT = eltype(x)
    n = length(VecT)
    Y = _call_batch(pf.dynamics, X, u, p, t)
    _check_rows(Y, n)
    noise = zeros(n)
    for i in eachindex(x)
        xi = _column_like(zero(VecT), Y, i)
        x[i] = d === nothing ? xi : xi + VecT(rand!(pf.rng, d, noise))
    end
    x
end

# X and W such that the augmented sigma points are the columns of [X; W]
_split_point_matrix(Z::StaticMatrix{L}, ::SVector{nx}) where {L,nx} = Z[SOneTo(nx), :], Z[StaticArrays.SUnitRange{nx+1,L-nx}(), :]
_split_point_matrix(Z, x) = Z[1:length(x), :], Z[length(x)+1:end, :]
