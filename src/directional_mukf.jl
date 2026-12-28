"""
    PartiallyLinearDynamics(A, B, d, c = 0; Bw = nothing)

Discrete-time dynamics on the form
```math
x_{t+1} = A x_t + c + B d(x_t, u_t, p, t)
```
where only the vector-valued function ``d`` is nonlinear. The function `d` may be a [`BatchedFunction`](@ref). When used in a [`DirectionalMUKF`](@ref), sigma points are propagated through ``d`` only, which reduces the computational cost when the output dimension of ``d`` is smaller than the state dimension.

`A`, `B`, `c` and `Bw` (see below) are arrays or functions of `(x, u, p, t)`. Functions are evaluated once per time step at the mean of the state estimate and may depend on `u, p, t`, but must not depend on `x`, since all nonlinear dependence on the state is represented by `d`. The effect of a control input is included in `c` or `d`.

The object is callable, `dynamics(x, u, p, t)` returns the next state.

# Noise input
When used in a [`DirectionalMUKF`](@ref) with augmented dynamics, `DirectionalMUKF{false,true}`, the noise `w` is an argument of `d`, and the dynamics are
```math
x_{t+1} = A x_t + c + B_w w_t + B d(x_t, u_t, p, t, w_t)
```
A noise input matrix that depends on `x` must be included in `d`. Omit `Bw` if the noise enters through `d` only. `dynamics(x, u, p, t, w)` returns the next state.

# Numerical accuracy
The covariances of the affine part and of ``B d``, and their cross-covariance, are computed separately and added. If the two parts nearly cancel each other, the rounding errors are large compared to the result, in particular with `Float32`. Pass the complete dynamics as a function to the filter in this case.
"""
struct PartiallyLinearDynamics{AT,BT,DT,CT,BWT}
    A::AT
    B::BT
    d::DT
    c::CT
    Bw::BWT
end
PartiallyLinearDynamics(A, B, d, c = 0; Bw = nothing) = PartiallyLinearDynamics(A, B, d, c, Bw)
has_ip(::PartiallyLinearDynamics) = false # The method with five arguments has a noise input
has_oop(::PartiallyLinearDynamics) = true

_array_or_call(a::Union{Number, AbstractArray}, x, u, p, t) = a
_array_or_call(a, x, u, p, t) = a(x, u, p, t)

function _affine_part(f::PartiallyLinearDynamics, A, x, u, p, t)
    A*x .+ _array_or_call(f.c, x, u, p, t)
end

function (f::PartiallyLinearDynamics)(x, u, p, t)
    A = get_mat(f.A, x, u, p, t)
    B = get_mat(f.B, x, u, p, t)
    _affine_part(f, A, x, u, p, t) .+ B*f.d(x, u, p, t)
end
function (f::PartiallyLinearDynamics)(x, u, p, t, w)
    A = get_mat(f.A, x, u, p, t)
    B = get_mat(f.B, x, u, p, t)
    x⁺ = _affine_part(f, A, x, u, p, t) .+ B*f.d(x, u, p, t, w)
    f.Bw === nothing ? x⁺ : x⁺ .+ get_mat(f.Bw, x, u, p, t)*w
end

# Integrators that provide PartiallyLinearDynamics together with the directions V, where both are computed once per time step
# from u, p, t. The functions below are extended for such integrators, see the extension for SeeToDee
integrator_Ts(dynamics) = nothing # The sample interval of the integrator
function check_integrator end
function evaluate_integrator end  # The PartiallyLinearDynamics and V at one time step

"""
    DirectionalMUKF(; dynamics, V, measurement_model, R1, d0, nu, Ts = 1.0, p = NullParameters(), weight_params = TrivialParams(), Ajac = nothing, names)
    DirectionalMUKF{IPD,AUGD}(; dynamics, V, measurement_model, R1, d0, nu, nw = nothing, kwargs...)

Marginalized Unscented Kalman Filter for dynamics that are nonlinear only along a few directions of the state space.

!!! warning "Experimental"
    This filter is currently considered experimental and the user interface may change in the future without respecting semantic versioning.

The dynamics is assumed to have the form
```math
x_{t+1} = A x_t + d(x_t^n, u_t, p, t) + w_t, \\quad x_t^n = V^T x_t, \\quad w_t \\sim \\mathcal{N}(0, R_1)
```
where the matrix `V` has size `nx × nxn` with linearly independent columns. As in the [`MUKF`](@ref), ``x^n`` is the part of the state that enters nonlinearly and `nxn` is its dimension, but here ``x^n`` may consist of linear combinations of state variables. The filter uses `2nxn + 1` sigma points, spread along the `nxn` directions in which the uncertainty of ``x^n`` affects the state, and propagates the remaining covariance with the Jacobian of the dynamics. The propagation is equivalent to that of an [`MUKF`](@ref) after a change of coordinates in which ``x^n = V^T x`` constitutes the nonlinear substate, but the state is never transformed. Compared to the [`MUKF`](@ref)
- The nonlinear directions may be linear combinations of state variables.
- The nonlinear directions may vary with time and with the input.
- One matrix ``A`` is shared by all sigma points, i.e., ``A`` must not depend on ``x^n``. If the dynamics do not satisfy this assumption, the propagation of the covariance not represented by the sigma points is based on a linearization around the mean, as in an [`ExtendedKalmanFilter`](@ref).

# Arguments
- `dynamics`: The discrete-time dynamics `x⁺ = f(x, u, p, t)` of the full state, a function `f(x⁺, x, u, p, t)` that operates in-place, a [`PartiallyLinearDynamics`](@ref), or an integrator from SeeToDee for partially linear continuous-time dynamics, see "Discretization" below. A `PartiallyLinearDynamics` avoids the computation of a Jacobian and propagates only the nonlinear part through the sigma points. A [`BatchedFunction`](@ref) is evaluated at all sigma points in one call.
- `V`: Matrix with the directions that enter nonlinearly, or a function `V(x, u, p, t)` that returns this matrix. The filter evaluates the function at the mean of the state estimate. The columns do not have to be orthonormal, but the result depends on their order, see the extended help.
- `measurement_model`: Any [measurement model](@ref measurement_models). A [`LinearMeasurementModel`](@ref) performs the exact update for linear measurements. A [`DirectionalMeasurementModel`](@ref) uses sigma points only along the directions that enter the measurement function nonlinearly, while a [`UKFMeasurementModel`](@ref) uses sigma points of the full state.
- `R1`: Covariance matrix of the dynamics noise, or a function `(x, u, p, t) -> R1`.
- `d0`: Initial distribution of the state.
- `nu`: Number of inputs.
- `Ts`: Sample interval. The default is the sample interval of the integrator if `dynamics` is an integrator from SeeToDee for partially linear dynamics.
- `p`: Parameters.
- `weight_params`: Unscented-transform parameters. The dimension of the sigma points is `nxn`, which affects the default choice [`TrivialParams`](@ref), see the extended help.
- `Ajac`: Jacobian of `dynamics` with respect to the state, a function `(x, u, p, t) -> A`, or a matrix. It is only used along directions orthogonal to the columns of `V`, terms that depend on `xn = V'x` may thus be omitted. The default is to use ForwardDiff. Must be omitted for [`PartiallyLinearDynamics`](@ref).
- `nw`: Dimension of the noise if the dynamics are augmented. Only required if `R1` is a function.
- `names`: A [`SignalNames`](@ref) object that specifies the names of the state, input and output signals.

The Boolean type parameters have the same meaning as for the [`UnscentedKalmanFilter`](@ref):
- `IPD`: The dynamics function operates in-place. If the type parameters are omitted, this is determined from the methods of the function. Specify the type parameter if the argument types of the function are restricted. A new output array is allocated for each evaluation.
- `AUGD`: The dynamics function is augmented with a noise input, see "Augmented dynamics" below. The default is `false`.

For maximum performance, let `d0`, `R1`, `V` and the output of `dynamics` be static arrays.

Smoothing is not supported. A cross-covariance `R12` in the measurement model is taken into account by the measurement update but not by [`simulate`](@ref), which draws independent noise samples.

# Discretization
If the continuous-time dynamics have the form ``\\dot x = A x + c(u, p, t) + B φ(V^T x, u, p, t)``, the integrators `SeeToDee.StrangSplitting` and `SeeToDee.ExponentialEuler` result in discrete-time dynamics with the same number of nonlinear directions. An object of either type can be passed as `dynamics`, and the arguments `V` and `Ajac` must then be omitted, since the directions of the discrete-time dynamics are computed by the integrator:
```julia
using SeeToDee
dynamics = SeeToDee.StrangSplitting(φ, A, B, V, Ts; c)
kf = DirectionalMUKF(; dynamics, measurement_model, R1, d0, nu)
```
If the integrator has a noise input, defined by its arguments `Bw` and `W`, use `DirectionalMUKF{false,true}`. See [Discretization for the DirectionalMUKF](@ref) for a comparison with other methods.

# Augmented dynamics
With `DirectionalMUKF{IPD,true}`, the noise enters through the dynamics function ``x_{t+1} = f(x_t, u_t, p, t, w_t)`` instead of being added to its output, in the same way as for an [`UnscentedKalmanFilter`](@ref) with augmented dynamics. This is required if the noise enters nonlinearly. In this case
- `R1` is the covariance matrix of ``w`` with size `nw × nw`, and no other noise is added.
- `V` has size `(nx + nw) × nxn`, and the directions refer to the vector `z = [x; w]`, i.e., `xn = V'z`. Noise inputs that enter linearly require no directions.
- `Ajac(x, u, p, t)`, if provided, returns the Jacobian of `dynamics` with respect to `z`, of size `nx × (nx + nw)`, evaluated at `w = 0`.
- `V'*blockdiag(R, R1)*V` must be positive definite.
- A cross-covariance `R12` in the measurement model refers to the contribution of the noise to the state ``x_{t+1}``, not to ``w``.

# Extended help
## Selection of the directions
A direction ``v`` can be excluded from ``V`` if the Jacobian of the dynamics times ``v`` is the same for all values of the state, with `u, p, t` fixed. Preferably, determine the directions from the model equations: the arguments of each nonlinear function, multiplication and condition that depend on the state are linear combinations ``v^T x`` of the state variables, possibly after a reformulation of the model, and the vectors ``v`` are the columns of ``V``.

If the equations are not available, the directions can be estimated from Jacobians evaluated at several states. If `As` is a vector of Jacobians evaluated for the same `u, p, t`, the directions that enter nonlinearly are estimated by the right singular vectors, with singular values larger than the rounding errors, of the matrix `reduce(vcat, [A - As[1] for A in As[2:end]])`. The states should include
- states along representative trajectories, from simulations or from the state estimates of another filter, that cover the operating modes of the system, and
- random perturbations of these states, with a magnitude that corresponds to the covariance of the state estimate, since the sigma points are located outside the trajectory.

The result is valid only for the evaluated states. Directions are missing if a branch of a condition, a saturation or a lookup table is not active for any of the states, and a dependence through the condition itself, e.g., a discontinuity, is not visible in the Jacobian. Include states in all known branches, and verify the result by comparing `dynamics(x + z, u, p, t) - dynamics(x, u, p, t)` with `A*z` for vectors `z` that are orthogonal to the columns of `V` and states `x` that were not used in the estimation. Repeat the calculation for several inputs, since the directions may depend on `u, p, t`. With augmented dynamics, the Jacobians are taken with respect to `[x; w]`, and both `x` and `w` must be varied. The discretization affects the result, since the stages of a Runge-Kutta method evaluate the nonlinearity at states that depend on additional state variables.

Two functions compute directions that represent most of the nonlinearity:
- [`nonlinear_directions`](@ref) computes the directions of the discrete-time dynamics from the matrices of partially linear continuous-time dynamics.
- [`estimate_nonlinear_directions`](@ref) computes the directions, and the significance of each direction, from Jacobians evaluated at states sampled from the distribution of the state estimate.

## Choice of weights
With [`TrivialParams`](@ref), the unscented transform estimates the mean of ``\\xi^2, \\xi \\sim \\mathcal{N}(0, 1)`` as `2nxn/(2nxn + 1)`. The error increases when `nxn` is reduced, for `nxn = 1` the estimate is 2/3. For `nxn ≤ 3`, the parameters `MerweParams(α = 1.0, β = 0.0, κ = 3.0 - nxn)` correspond to the exact second and fourth moments of ``\\xi`` along each direction in which the sigma points are placed.

## Order and scaling of the directions
The matrix `V'*R*V` must be positive definite, where `R` is the covariance of the state, or `blockdiag(R, R1)` with augmented dynamics. The columns of `V` must thus be linearly independent, but they do not have to be orthonormal.

The result depends on the order of the columns of `V` if `nxn > 1`. The displacements of the sigma points from the mean are proportional to the columns of `R*V/U`, where `U` is the Cholesky factor of `V'*R*V`. A different order corresponds to an orthogonal transformation of these columns, which preserves the mean and covariance represented by the sigma points, but in general changes the estimates for nonlinear functions. No order is more accurate in general. The same applies to other changes of basis, with the exception of those for which column `j` of the new matrix is a linear combination of the columns `1:j` of `V`: apart from rounding errors, scaling of the columns and orthonormalization by a QR factorization without column permutations do not affect the result.

## Example
The nonlinearity below depends on the sum of the two state variables, which implies that no partitioning of the state variables reduces the number of sigma points, while a single direction is sufficient for the `DirectionalMUKF`.
```julia
using LowLevelParticleFilters, StaticArrays
f(x, u, p, t) = SA[0.9x[1] + 0.1x[2], 0.8x[2] + 0.2sin(x[1] + x[2])]
V  = SA[1.0; 1.0;;]
mm = LinearMeasurementModel(SA[1.0 0.0], 0, SA[0.1;;])
R1 = SA[0.01 0.0; 0.0 0.01]
d0 = LowLevelParticleFilters.SimpleMvNormal(SA[0.0, 0.0], SA[1.0 0.0; 0.0 1.0])
kf = DirectionalMUKF(; dynamics = f, V, measurement_model = mm, R1, d0, nu = 0)
```
"""
mutable struct DirectionalMUKF{IPD,AUGD,DT,VT,JT,MMT,R1T,D0T,XT,RT,TS,P,WP,W0} <: AbstractKalmanFilter
    dynamics::DT
    V::VT
    Ajac::JT # nothing if the dynamics are partially linear
    measurement_model::MMT
    R1::R1T
    d0::D0T
    x::XT
    R::RT
    t::Int
    Ts::TS
    nx::Int
    nu::Int
    ny::Int
    p::P
    weight_params::WP
    names::SignalNames
    w0::W0 # Mean of the noise input, nothing for additive noise
    function DirectionalMUKF{IPD,AUGD}(dynamics::DT, V::VT, Ajac::JT, measurement_model::MMT, R1::R1T, d0::D0T, x::XT, R::RT, t, Ts::TS, nx, nu, ny, p::P, weight_params::WP, names, w0::W0) where {IPD,AUGD,DT,VT,JT,MMT,R1T,D0T,XT,RT,TS,P,WP,W0}
        new{IPD,AUGD,DT,VT,JT,MMT,R1T,D0T,XT,RT,TS,P,WP,W0}(dynamics, V, Ajac, measurement_model, R1, d0, x, R, t, Ts, nx, nu, ny, p, weight_params, names, w0)
    end
end

# A function f(x, u, p, t) for which only a method that operates in-place is defined
_only_ip(f) = has_ip(f) && !has_oop(f)

DirectionalMUKF(; dynamics, kwargs...) = DirectionalMUKF{_only_ip(dynamics),false}(; dynamics, kwargs...)

function DirectionalMUKF{IPD,AUGD}(;
    dynamics,
    V = nothing,
    measurement_model::AbstractMeasurementModel,
    R1,
    d0,
    nu::Int,
    Ts = something(integrator_Ts(dynamics), 1.0),
    p = NullParameters(),
    weight_params = TrivialParams(),
    Ajac = nothing,
    nw = nothing,
    names = default_names(length(d0), nu, measurement_model.ny, "DirectionalMUKF"),
) where {IPD,AUGD}
    nx = length(d0)
    IPD && dynamics isa Union{PartiallyLinearDynamics,BatchedFunction} && throw(ArgumentError("Dynamics of type $(nameof(typeof(dynamics))) are out-of-place."))
    if AUGD
        if nw === nothing
            R1 isa AbstractArray || throw(ArgumentError("The keyword argument nw is required when the dynamics are augmented and R1 is not an array."))
            nw = size(R1, 1)
        end
        R1 isa AbstractMatrix && size(R1) != (nw, nw) && throw(ArgumentError("R1 must have size ($nw, $nw), got $(size(R1))."))
    else
        nw = 0
        dynamics isa PartiallyLinearDynamics && dynamics.Bw !== nothing && throw(ArgumentError("A PartiallyLinearDynamics with a noise input matrix Bw requires augmented dynamics, DirectionalMUKF{false,true}(...)."))
    end
    is_integrator = integrator_Ts(dynamics) !== nothing
    uses_jacobian = !(is_integrator || dynamics isa PartiallyLinearDynamics)
    if is_integrator
        V === nothing || throw(ArgumentError("The argument V must be omitted for dynamics of type $(nameof(typeof(dynamics))), which provide the directions."))
        IPD && throw(ArgumentError("Dynamics of type $(nameof(typeof(dynamics))) are out-of-place."))
        check_integrator(dynamics, AUGD, nw, Ts)
    elseif V === nothing
        throw(ArgumentError("The keyword argument V is required for dynamics of type $(typeof(dynamics))."))
    end
    if !uses_jacobian
        Ajac === nothing || throw(ArgumentError("The argument Ajac must be omitted for dynamics of type $(nameof(typeof(dynamics)))."))
    elseif Ajac === nothing && !AUGD
        f = _oop(Val(IPD), dynamics, nx)
        Ajac = DefaultJacobian((x, u, p, t) -> ForwardDiff.jacobian(x -> f(x, u, p, t), x))
    end
    if V isa AbstractMatrix
        nz = nx + nw
        size(V, 2) == 0 && throw(ArgumentError("V has no columns, which corresponds to affine dynamics. Use a KalmanFilter or an ExtendedKalmanFilter for such dynamics."))
        size(V, 1) == nz && 1 <= size(V, 2) <= nz || throw(ArgumentError("V must have $nz rows and between 1 and $nz columns, got size $(size(V))."))
    end
    x = convert_x0_type(mean(d0))
    R = convert_cov_type(R1, cov(d0))
    # The covariance becomes dense when propagated
    R = R isa SMatrix || R isa Matrix ? R : R isa StaticCovMat ? SMatrix{nx,nx}(R) : Matrix(R)
    if R isa SMatrix
        x = SVector{nx}(x)
        if V isa AbstractMatrix
            V = SMatrix{nx + nw,size(V, 2)}(V)
        end
    end
    w0 = nothing
    if AUGD
        w0 = x isa SVector ? zero(SVector{nw,eltype(x)}) : zeros(eltype(x), nw)
        if Ajac === nothing && uses_jacobian
            Ajac = _augmented_jacobian(_oop(Val(IPD), dynamics, nx), w0)
        end
    end
    DirectionalMUKF{IPD,AUGD}(dynamics, V, Ajac, measurement_model, R1, SimpleMvNormal(copy(x), copy(R)), x, R, 0, Ts, nx, nu, measurement_model.ny, p, weight_params, names, w0)
end

# Out-of-place function with output dimension n that calls a function that operates in-place
struct OutOfPlace{F}
    f::F
    n::Int
end
function (f::OutOfPlace)(x, u, p, t, w...)
    y = fill!(similar(x, promote_type(eltype(x), map(eltype, w)...), f.n), 0)
    f.f(y, x, u, p, t, w...)
    y
end
_oop(::Val{true}, f::F, n) where F = OutOfPlace(f, n)
_oop(::Val{false}, f::F, n) where F = f

function Base.getproperty(kf::DirectionalMUKF, s::Symbol)
    s ∈ fieldnames(typeof(kf)) && return getfield(kf, s)
    s === :R2 && return getfield(kf, :measurement_model).R2
    s === :nw && return (w0 = getfield(kf, :w0); w0 === nothing ? getfield(kf, :nx) : length(w0))
    s === :measurement && return measurement(getfield(kf, :measurement_model))
    throw(ArgumentError("$(typeof(kf)) has no property named $s"))
end

# For dynamics with noise input, the sigma points are z = [x; w] with covariance blockdiag(R, Rw). The block structure is used
# in all products. The argument w0 is the mean of the noise, w0 = nothing denotes additive noise and z = x
_augment(x, ::Nothing) = x
_augment(x, w0) = [x; w0]
_state_rows(z::StaticArray, ::SVector{nx}) where nx = _rows(z, SOneTo(nx))
_state_rows(z, x) = _rows(z, 1:length(x))
_noise_rows(z::StaticArray, ::SVector{nx}, ::SVector{nw}) where {nx,nw} = _rows(z, StaticArrays.SUnitRange{nx+1,nw}())
_noise_rows(z, x, w0) = _rows(z, length(x)+1:length(x)+length(w0))
_rows(z::AbstractVector, inds) = z[inds]
_rows(z::AbstractMatrix, inds) = z[inds, :]
_state_cols(M::StaticArray, ::SVector{nx}) where nx = M[:, SOneTo(nx)]
_state_cols(M, x) = M[:, 1:length(x)]
_noise_cols(M::StaticArray, ::SVector{nx}, ::SVector{nw}) where {nx,nw} = M[:, StaticArrays.SUnitRange{nx+1,nw}()]
_noise_cols(M, x, w0) = M[:, length(x)+1:length(x)+length(w0)]

_call_augmented(f, z, x, ::Nothing, u, p, t) = f(z, u, p, t)
_call_augmented(f, z, x, w0, u, p, t) = f(_state_rows(z, x), u, p, t, _noise_rows(z, x, w0))
_augmented_jacobian(f, w0) = DefaultJacobian((x, u, p, t) -> ForwardDiff.jacobian(z -> _call_augmented(f, z, x, w0, u, p, t), _augment(x, w0)))

_noise_covariance(R1, ::Nothing) = nothing
_noise_covariance(R1, ::SVector{nw}) where nw = SMatrix{nw,nw}(R1)
_noise_covariance(R1, w0) = R1

# blockdiag(R, Rw)*V and A*blockdiag(R, Rw)*A', where A is the Jacobian with respect to z
_covariance_times(R, ::Nothing, V, x, w0) = R*V
_covariance_times(R, Rw, V, x, w0) = [R*_state_rows(V, x); Rw*_noise_rows(V, x, w0)]
_propagate_covariance(A, R, ::Nothing, x, w0) = A*R*A'
function _propagate_covariance(A, R, Rw, x, w0)
    Ax = _state_cols(A, x)
    Aw = _noise_cols(A, x, w0)
    Ax*R*Ax' + Aw*Rw*Aw'
end

# Center point followed by m + s*G[:, j] and m - s*G[:, j], as a tuple for static arrays and as a vector otherwise
function _directional_points(m, G::SMatrix{<:Any,nxn}, s) where nxn
    ntuple(Val(2nxn + 1)) do i
        i == 1 ? m : i <= nxn + 1 ? m + s*G[:, i-1] : m - s*G[:, i-1-nxn]
    end
end
function _directional_points(m, G, s)
    nxn = size(G, 2)
    [i == 1 ? m : i <= nxn + 1 ? m + s*G[:, i-1] : m - s*G[:, i-1-nxn] for i in 1:2nxn+1]
end

# Values of f at the sigma points m, m ± s*G[:, j], as a collection of vectors, or as a matrix if f is a BatchedFunction
# The type parameter F is required for specialization, since f is not called directly
function _evaluate_points(f::F, m, G, s, x, w0, u, p, t) where F
    map(zi -> _call_augmented(f, zi, x, w0, u, p, t), _directional_points(m, G, s))
end
function _evaluate_points(f::BatchedFunction, m, G, s, x, w0, u, p, t)
    Z = _directional_point_matrix(m, G, s)
    w0 === nothing ? _call_batch(f, Z, u, p, t) : _call_batch(f, _state_rows(Z, x), u, p, t, _noise_rows(Z, x, w0))
end

_directional_point_matrix(m, G::SMatrix, s) = hcat(_directional_points(m, G, s)...)
_directional_point_matrix(m, G, s) = [m (m .+ s .* G) (m .- s .* G)]

_outer_points(Y::Tuple) = Base.tail(Y)
_outer_points(Y::AbstractVector) = @view Y[2:end]

_symmetric_differences(Y::Tuple, ::SMatrix{<:Any,nxn}) where nxn = hcat(ntuple(i -> Y[1+i] - Y[1+nxn+i], Val(nxn))...)
_symmetric_differences(Y, G) = (nxn = size(G, 2); reduce(hcat, [Y[1+i] - Y[1+nxn+i] for i in 1:nxn]))

# Function values as a matrix
function _symmetric_differences(Y::StaticMatrix{<:Any,N}, ::SMatrix{<:Any,nxn}) where {N,nxn}
    Y[:, StaticArrays.SUnitRange{2,nxn}()] - Y[:, StaticArrays.SUnitRange{nxn+2,nxn}()]
end
_symmetric_differences(Y::AbstractMatrix, G) = (nxn = size(G, 2); Y[:, 2:nxn+1] - Y[:, nxn+2:2nxn+1])
_outer_columns(Y::StaticMatrix{<:Any,N}) where N = Y[:, StaticArrays.SUnitRange{2,N-1}()]
_outer_columns(Y::AbstractMatrix) = Y[:, 2:end]

# Weighted mean and covariance of the propagated points. The mean is computed from deviations from the center point,
# which avoids the cancellation of large terms when the spread is small. If the center weight of the covariance is negative,
# the equivalent expression in terms of the same deviations is used for the covariance, for the same reason
# sum(f, ::Tuple) calls mapfoldl, which is used also by loglik. With sum, predict! allocated memory if loglik was the first function to be compiled
_sum(f::F, Y::NTuple{N,Any}) where {F,N} = +(ntuple(i -> f(Y[i]), Val(N))...)
_sum(f, Y) = sum(f, Y)
function _directional_moments(Y, W)
    Yo = _outer_points(Y)
    δ = W.wmi*_sum(y -> y - Y[1], Yo)
    m = Y[1] + δ
    if W.wc < 0
        c = W.wc + length(Yo)*W.wci - 2*W.wci/W.wmi
        return m, W.wci*_sum(y -> (y - Y[1])*(y - Y[1])', Yo) + c*δ*δ'
    end
    m, W.wc*(Y[1] - m)*(Y[1] - m)' + W.wci*_sum(y -> (y - m)*(y - m)', Yo)
end

function _directional_moments(Y::AbstractMatrix, W)
    Y1 = Y[:, 1]
    Yo = _outer_columns(Y)
    D = Yo .- Y1
    δ = W.wmi*vec(sum(D, dims = 2))
    m = Y1 + δ
    if W.wc < 0
        c = W.wc + size(D, 2)*W.wci - 2*W.wci/W.wmi
        return m, W.wci*(D*D') + c*δ*δ'
    end
    D = Yo .- m
    m, W.wc*δ*δ' + W.wci*(D*D')
end

# G such that G*G' = R*V*inv(V'*R*V)*V'*R, i.e., the part of R that is correlated with V'x, and the Cholesky factor of V'*R*V
function _directional_factor(RV, V, t)
    S = symmetrize(V'*RV)
    F = cholesky(Symmetric(S); check = false)
    issuccess(F) || throw_factorization_failure(F, "covariance of the nonlinear directions V'x", t, "V'*R*V", S)
    RV/F.U, F.U
end

# A*P with P = I - R*V*inv(V'*R*V)*V'. The covariance conditioned on V'x is P*R*P', and P*R = P*R*P'. This form is positive
# semidefinite also in the presence of rounding errors, in contrast to R - G*G'
_project(A, G, U, V) = A - (A*(G/U'))*V'

function _directional_propagate(f::F, Ajac::JT, x, w0, R, Rw, G, U, V, W, u, p, t) where {F,JT}
    Y = _evaluate_points(f, _augment(x, w0), G, sqrt(W.W), x, w0, u, p, t)
    m, S = _directional_moments(Y, W)
    if size(G, 1) > size(G, 2)
        A = get_mat(Ajac, x, u, p, t)
        S = S + _propagate_covariance(_project(A, G, U, V), R, Rw, x, w0)
    end
    m, S
end

function _directional_propagate(f::PartiallyLinearDynamics, ::Nothing, x, w0, R, Rw, G, U, V, W, u, p, t)
    A = get_mat(f.A, x, u, p, t)
    B = get_mat(f.B, x, u, p, t)
    s = sqrt(W.W)
    D = _evaluate_points(f.d, _augment(x, w0), G, s, x, w0, u, p, t)
    d, Sdd = _directional_moments(D, W)
    Szd = G*_symmetric_differences(D, G)'*(W.wci*s) # cov(z, d)
    if w0 === nothing
        M = (A*Szd + B*Sdd/2)*B'
        S = A*R*A' + M + M'
    elseif f.Bw === nothing
        M = (A*_state_rows(Szd, x) + B*Sdd/2)*B'
        S = A*R*A' + M + M'
    else
        Bw = get_mat(f.Bw, x, u, p, t)
        M = (A*_state_rows(Szd, x) + Bw*_noise_rows(Szd, x, w0) + B*Sdd/2)*B'
        S = A*R*A' + Bw*Rw*Bw' + M + M'
    end
    _affine_part(f, A, x, u, p, t) + B*d, S
end

"""
    DirectionalMeasurementModel(measurement, R2; ny, V, Cjac = nothing, weight_params = TrivialParams())

Measurement model ``y = g(x, u, p, t) + e, \\; e \\sim \\mathcal{N}(0, R_2)`` for functions ``g`` that are nonlinear only along a few directions of the state space, i.e., functions of the form
```math
g(x, u, p, t) = C x + g_n(V^T x, u, p, t)
```
The measurement update uses `2nxn + 1` sigma points, where `nxn` is the number of columns of `V`, and propagates the remaining covariance with the Jacobian of ``g``, in the same way as the prediction of the [`DirectionalMUKF`](@ref). The model can be used with any Kalman-type filter that stores the mean and the covariance matrix of the state, i.e., not with square-root filters, the [`EnsembleKalmanFilter`](@ref) and the UKF for DAE systems.

# Arguments
- `measurement`: The measurement function ``g`` of the full state, `measurement(x, u, p, t)`, or `measurement(y, x, u, p, t)` for a function that operates in-place. The latter is detected automatically, or specified by `DirectionalMeasurementModel{true}(...)`. A [`BatchedFunction`](@ref) is evaluated at all sigma points in one call.
- `R2`: Covariance matrix of the measurement noise, or a function `(x, u, p, t) -> R2`.
- `ny`: Number of outputs.
- `V`: Matrix of size `nx × nxn` with linearly independent columns, or a function `(x, u, p, t) -> V` that is evaluated at the mean of the state estimate. The directions are those that enter the measurement function nonlinearly, they are in general different from the directions of the dynamics. The matrix `V'R*V` must be positive definite, where `R` is the covariance matrix of the state estimate. The result depends on the order of the columns, see the extended help of [`DirectionalMUKF`](@ref).
- `Cjac`: Jacobian of `measurement` with respect to the state, a function `(x, u, p, t) -> C`, or a matrix. It is only used along directions orthogonal to the columns of `V`, terms that depend on `V'x` may thus be omitted. The default is to use ForwardDiff.
- `weight_params`: Unscented-transform parameters, see the extended help of [`DirectionalMUKF`](@ref) for the choice when `nxn` is small.
"""
struct DirectionalMeasurementModel{IPM,MT,RT,VT,CJ,WP} <: AbstractMeasurementModel
    measurement::MT
    R2::RT
    ny::Int
    V::VT
    Cjac::CJ
    weight_params::WP
    function DirectionalMeasurementModel{IPM}(measurement::MT, R2::RT; ny::Int, V::VT, Cjac = nothing, weight_params::WP = TrivialParams()) where {IPM,MT,RT,VT,WP}
        if Cjac === nothing
            g = _oop(Val(IPM), measurement, ny)
            Cjac = DefaultJacobian((x, u, p, t) -> ForwardDiff.jacobian(x -> g(x, u, p, t), x))
        end
        new{IPM,MT,RT,VT,typeof(Cjac),WP}(measurement, R2, ny, V, Cjac, weight_params)
    end
end

DirectionalMeasurementModel(measurement, R2; kwargs...) = DirectionalMeasurementModel{_only_ip(measurement)}(measurement, R2; kwargs...)

isinplace(::DirectionalMeasurementModel{IPM}) where IPM = IPM
has_oop(::DirectionalMeasurementModel{IPM}) where IPM = !IPM

function output_moments(kf, model::DirectionalMeasurementModel{IPM}, u, p, t, R2) where IPM
    (; x, R) = kf
    V = get_mat(model.V, x, u, p, t)
    G, U = _directional_factor(R*V, V, kf.t)
    W = UKFWeights(model.weight_params, size(V, 2), eltype(x))
    s = sqrt(W.W)
    Y = _evaluate_points(_oop(Val(IPM), model.measurement, model.ny), x, G, s, x, nothing, u, p, t)
    ŷ, S = _directional_moments(Y, W)
    Pxy = G*_symmetric_differences(Y, G)'*(W.wci*s)
    if size(G, 1) > size(G, 2)
        CP = _project(get_mat(model.Cjac, x, u, p, t), G, U, V)
        RCP = R*CP'
        S = S + CP*RCP
        # RCP is equal to P*RCP in exact arithmetic. The projection removes the component along V that is caused by rounding
        # errors in CP and makes Pxy inconsistent with S
        Pxy = Pxy + RCP - G*(U'\(V'*RCP))
    end
    ŷ, symmetrize(S) + R2, Pxy
end

function correct!(kf::AbstractKalmanFilter, model::DirectionalMeasurementModel, u, y, p = parameters(kf), t::Real = index(kf)*kf.Ts; R2 = get_mat(model.R2, kf.x, u, p, t))
    kf isa Union{SqKalmanFilter, SqExtendedKalmanFilter, EnsembleKalmanFilter, DAEUnscentedKalmanFilter} &&
        throw(ArgumentError("DirectionalMeasurementModel does not support filters of type $(nameof(typeof(kf)))."))
    ŷ, S, Pxy = output_moments(kf, model, u, p, t, R2)
    e = y - ŷ
    Sᵪ = cholesky(Symmetric(S); check = false)
    issuccess(Sᵪ) || throw_factorization_failure(Sᵪ, "innovation covariance", kf.t, "S", S)
    K = Pxy/Sᵪ
    kf.x += K*e
    RmKSKT!(kf, K, S)
    ll = extended_logpdf(SimpleMvNormal(PDMat(S, Sᵪ)), e)
    (; ll, e, S, Sᵪ, K)
end

function _dynamics_and_directions(kf::DirectionalMUKF{IPD,AUGD}, x, u, p, t) where {IPD,AUGD}
    integrator_Ts(kf.dynamics) === nothing || return evaluate_integrator(kf.dynamics, Val(AUGD), u, p, t)
    _oop(Val(IPD), kf.dynamics, kf.nx), get_mat(kf.V, x, u, p, t)
end

function predict!(kf::DirectionalMUKF, u, p = parameters(kf), t::Real = index(kf)*kf.Ts; R1 = get_mat(kf.R1, kf.x, u, p, t))
    (; x, R, w0) = kf
    Rw = _noise_covariance(R1, w0)
    dynamics, V = _dynamics_and_directions(kf, x, u, p, t)
    G, U = _directional_factor(_covariance_times(R, Rw, V, x, w0), V, kf.t)
    W = UKFWeights(kf.weight_params, size(V, 2), eltype(x))
    m, S = _directional_propagate(dynamics, kf.Ajac, x, w0, R, Rw, G, U, V, W, u, p, t)
    kf.x = m
    kf.R = w0 === nothing ? symmetrize(S + R1) : symmetrize(S)
    kf.t += 1
    nothing
end

function correct!(kf::DirectionalMUKF, u, y, p, t::Real; kwargs...)
    correct!(kf, kf.measurement_model, u, y, p, t; kwargs...)
end

dynamics(kf::DirectionalMUKF) = kf.dynamics
measurement(kf::DirectionalMUKF) = measurement(kf.measurement_model)

function sample_state(kf::DirectionalMUKF{IPD,AUGD}, x, u, p = parameters(kf), t = index(kf)*kf.Ts; noise = true) where {IPD,AUGD}
    f = _oop(Val(IPD), kf.dynamics, kf.nx)
    if AUGD
        w = noise ? rand(SimpleMvNormal(get_mat(kf.R1, x, u, p, t))) : copy(kf.w0)
        return f(x, u, p, t, w)
    end
    xp = f(x, u, p, t)
    noise ? xp .+ rand(SimpleMvNormal(get_mat(kf.R1, x, u, p, t))) : xp
end
sample_measurement(kf::DirectionalMUKF, x, u, p = parameters(kf), t = index(kf)*kf.Ts; noise = true) = _sample_measurement(kf.measurement_model, x, u, p, t, noise)

function _sample_measurement(mm::AbstractMeasurementModel, x, u, p, t, noise)
    g = _oop(Val(isinplace(mm)), measurement(mm), mm.ny)
    if mm isa UKFMeasurementModel{<:Any,true}
        R2 = get_mat(mm.R2, x, u, p, t)
        return g(x, u, p, t, noise ? rand(SimpleMvNormal(R2)) : _zero_noise(R2))
    end
    y = g(x, u, p, t)
    noise ? y .+ rand(SimpleMvNormal(get_mat(mm.R2, x, u, p, t))) : y
end
_sample_measurement(mm::CompositeMeasurementModel, args...) = mapreduce(m -> _sample_measurement(m, args...), vcat, mm.models)
