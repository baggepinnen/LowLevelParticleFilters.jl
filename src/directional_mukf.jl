"""
    PartiallyLinearDynamics(A, B, d, c = 0; Bw = nothing)

Discrete-time dynamics on the form
```math
x_{t+1} = A x_t + c + B d(x_t, u_t, p, t)
```
where only the vector-valued function ``d`` is nonlinear. When used in a [`DirectionalMUKF`](@ref), sigma points are propagated through ``d`` only, which reduces the computational cost when the output dimension of ``d`` is smaller than the state dimension.

`A`, `B`, `c` and `Bw` (see below) are arrays or functions of `(x, u, p, t)`. Functions are evaluated once per time step at the mean of the state estimate and may depend on `u, p, t`, but must not depend on `x`, since all nonlinear dependence on the state is represented by `d`. The effect of a control input is included in `c` or `d`.

The object is callable, `dynamics(x, u, p, t)` returns the next state.

# Noise input
When used in a [`DirectionalMUKF`](@ref) with `augmented_dynamics = true`, the noise `w` is an argument of `d`, and the dynamics are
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

@inline _array_or_call(a::Union{Number, AbstractArray}, x, u, p, t) = a
@inline _array_or_call(a, x, u, p, t) = a(x, u, p, t)

@inline function _affine_part(f::PartiallyLinearDynamics, A, x, u, p, t)
    A*x .+ _array_or_call(f.c, x, u, p, t)
end

@inline function (f::PartiallyLinearDynamics)(x, u, p, t)
    A = get_mat(f.A, x, u, p, t)
    B = get_mat(f.B, x, u, p, t)
    _affine_part(f, A, x, u, p, t) .+ B*f.d(x, u, p, t)
end
@inline function (f::PartiallyLinearDynamics)(x, u, p, t, w)
    A = get_mat(f.A, x, u, p, t)
    B = get_mat(f.B, x, u, p, t)
    x⁺ = _affine_part(f, A, x, u, p, t) .+ B*f.d(x, u, p, t, w)
    f.Bw === nothing ? x⁺ : x⁺ .+ get_mat(f.Bw, x, u, p, t)*w
end

"""
    DirectionalMUKF(; dynamics, V, measurement_model, R1, d0, nu, Ts = 1.0, p = NullParameters(), weight_params = TrivialParams(), Ajac = nothing, augmented_dynamics = false, nw = nothing, names)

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
- `dynamics`: The discrete-time dynamics `x⁺ = f(x, u, p, t)` of the full state, which must be out-of-place, or a [`PartiallyLinearDynamics`](@ref). The latter avoids the computation of a Jacobian and propagates only the nonlinear part through the sigma points.
- `V`: Matrix with the directions that enter nonlinearly, or a function `V(x, u, p, t)` that returns this matrix. The filter evaluates the function at the mean of the state estimate.
- `measurement_model`: Any out-of-place [measurement model](@ref measurement_models) with additive noise. A [`LinearMeasurementModel`](@ref) performs the exact update for linear measurements. A [`DirectionalMeasurementModel`](@ref) uses sigma points only along the directions that enter the measurement function nonlinearly, while a [`UKFMeasurementModel`](@ref) uses sigma points of the full state.
- `R1`: Covariance matrix of the dynamics noise, or a function `(x, u, p, t) -> R1`.
- `d0`: Initial distribution of the state.
- `nu`: Number of inputs.
- `Ts`: Sample interval.
- `p`: Parameters.
- `weight_params`: Unscented-transform parameters. The dimension of the sigma points is `nxn`, which affects the default choice [`TrivialParams`](@ref), see the extended help.
- `Ajac`: Jacobian of `dynamics` with respect to the state, a function `(x, u, p, t) -> A`, or a matrix. It is only used along directions orthogonal to the columns of `V`, terms that depend on `xn = V'x` may thus be omitted. The default is to use ForwardDiff. Must be omitted for [`PartiallyLinearDynamics`](@ref).
- `augmented_dynamics`: If `true`, the noise is an argument of the dynamics, see the section on noise inputs below.
- `nw`: Dimension of the noise if `augmented_dynamics = true`. Only required if `R1` is a function.
- `names`: A [`SignalNames`](@ref) object that specifies the names of the state, input and output signals.

For maximum performance, let `d0`, `R1`, `V` and the output of `dynamics` be static arrays.

Smoothing is not supported. A cross-covariance `R12` in the measurement model is taken into account by the measurement update but not by [`simulate`](@ref), which draws independent noise samples.

# Noise as an argument of the dynamics
With `augmented_dynamics = true`, the noise enters through the dynamics function ``x_{t+1} = f(x_t, u_t, p, t, w_t)`` instead of being added to its output, in the same way as for an [`UnscentedKalmanFilter`](@ref) with augmented dynamics. This is required if the noise enters nonlinearly. In this case
- `R1` is the covariance matrix of ``w`` with size `nw × nw`, and no other noise is added.
- `V` has size `(nx + nw) × nxn`, and the directions refer to the vector `z = [x; w]`, i.e., `xn = V'z`. Noise inputs that enter linearly require no directions.
- `Ajac(x, u, p, t)`, if provided, returns the Jacobian of `dynamics` with respect to `z`, of size `nx × (nx + nw)`, evaluated at `w = 0`.
- `V'*blockdiag(R, R1)*V` must be positive definite.
- A cross-covariance `R12` in the measurement model refers to the contribution of the noise to the state ``x_{t+1}``, not to ``w``.

# Extended help
## Selection of the directions
A direction ``v`` can be excluded from ``V`` if the Jacobian of the dynamics times ``v`` is the same for all values of the state, with `u, p, t` fixed. If `Js` is a vector of Jacobians evaluated at many randomly sampled states for the same `u, p, t`, the directions that enter nonlinearly can be estimated by the right singular vectors, with singular values larger than the rounding errors, of the matrix `reduce(vcat, [J - Js[1] for J in Js[2:end]])`. Too few samples, or samples confined to a region in which the dynamics are linear, result in missing directions. Repeat the calculation for several inputs, since the directions may depend on `u, p, t`. With `augmented_dynamics = true`, the Jacobians are taken with respect to `[x; w]`, and both `x` and `w` must be sampled. The discretization affects the result, since the stages of a Runge-Kutta method evaluate the nonlinearity at states that depend on additional state variables.

## Choice of weights
With [`TrivialParams`](@ref), the unscented transform estimates the mean of ``\\xi^2, \\xi \\sim \\mathcal{N}(0, 1)`` as `2nxn/(2nxn + 1)`. The error increases when `nxn` is reduced, for `nxn = 1` the estimate is 2/3. For `nxn ≤ 3`, the parameters `MerweParams(α = 1.0, β = 0.0, κ = 3.0 - nxn)` correspond to the exact second and fourth moments of ``\\xi`` along each direction in which the sigma points are placed.

The matrix `V'*R*V` must be positive definite, where `R` is the covariance of the state. The sigma points depend on the choice of basis: two matrices `V` that span the same directions may result in different estimates for a nonlinear function.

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
mutable struct DirectionalMUKF{DT,VT,JT,MMT,R1T,D0T,XT,RT,TS,P,WP,W0} <: AbstractKalmanFilter
    dynamics::DT
    V::VT
    Ajac::JT # nothing for PartiallyLinearDynamics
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
end

Base.@constprop :aggressive function DirectionalMUKF(;
    dynamics,
    V,
    measurement_model::AbstractMeasurementModel,
    R1,
    d0,
    nu::Int,
    Ts = 1.0,
    p = NullParameters(),
    weight_params = TrivialParams(),
    Ajac = nothing,
    augmented_dynamics::Bool = false,
    nw = nothing,
    names = default_names(length(d0), nu, measurement_model.ny, "DirectionalMUKF"),
)
    nx = length(d0)
    if augmented_dynamics
        if nw === nothing
            R1 isa AbstractArray || throw(ArgumentError("The keyword argument nw is required when augmented_dynamics = true and R1 is not an array."))
            nw = size(R1, 1)
        end
        R1 isa AbstractMatrix && size(R1) != (nw, nw) && throw(ArgumentError("R1 must have size ($nw, $nw), got $(size(R1))."))
    else
        nw = 0
        dynamics isa PartiallyLinearDynamics && dynamics.Bw !== nothing && throw(ArgumentError("A PartiallyLinearDynamics with a noise input matrix Bw requires augmented_dynamics = true."))
    end
    !augmented_dynamics && has_ip(dynamics) && !has_oop(dynamics) && throw(ArgumentError("DirectionalMUKF requires out-of-place dynamics f(x, u, p, t)."))
    isinplace(measurement_model) && throw(ArgumentError("DirectionalMUKF requires an out-of-place measurement model."))
    measurement_model isa UKFMeasurementModel{false,true} && throw(ArgumentError("DirectionalMUKF does not support measurement models with augmented noise."))
    if dynamics isa PartiallyLinearDynamics
        Ajac === nothing || throw(ArgumentError("The argument Ajac must be omitted when the dynamics is a PartiallyLinearDynamics."))
    elseif Ajac === nothing && !augmented_dynamics
        Ajac = DefaultJacobian((x, u, p, t) -> ForwardDiff.jacobian(x -> dynamics(x, u, p, t), x))
    end
    if V isa AbstractMatrix
        nz = nx + nw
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
    if augmented_dynamics
        w0 = x isa SVector ? zero(SVector{nw,eltype(x)}) : zeros(eltype(x), nw)
        if Ajac === nothing && !(dynamics isa PartiallyLinearDynamics)
            Ajac = _augmented_jacobian(dynamics, w0)
        end
    end
    DirectionalMUKF(dynamics, V, Ajac, measurement_model, R1, SimpleMvNormal(copy(x), copy(R)), x, R, 0, Ts, nx, nu, measurement_model.ny, p, weight_params, names, w0)
end

function Base.getproperty(kf::DirectionalMUKF, s::Symbol)
    s ∈ fieldnames(typeof(kf)) && return getfield(kf, s)
    s === :R2 && return getfield(kf, :measurement_model).R2
    s === :nw && return (w0 = getfield(kf, :w0); w0 === nothing ? getfield(kf, :nx) : length(w0))
    s === :measurement && return measurement(getfield(kf, :measurement_model))
    throw(ArgumentError("$(typeof(kf)) has no property named $s"))
end

# For dynamics with noise input, the sigma points are z = [x; w] with covariance blockdiag(R, Rw). The block structure is used
# in all products. The argument w0 is the mean of the noise, w0 = nothing denotes additive noise and z = x
@inline _augment(x, ::Nothing) = x
@inline _augment(x, w0) = [x; w0]
@inline _state_rows(z::StaticArray, ::SVector{nx}) where nx = _rows(z, SOneTo(nx))
@inline _state_rows(z, x) = _rows(z, 1:length(x))
@inline _noise_rows(z::StaticArray, ::SVector{nx}, ::SVector{nw}) where {nx,nw} = _rows(z, StaticArrays.SUnitRange{nx+1,nw}())
@inline _noise_rows(z, x, w0) = _rows(z, length(x)+1:length(x)+length(w0))
@inline _rows(z::AbstractVector, inds) = z[inds]
@inline _rows(z::AbstractMatrix, inds) = z[inds, :]
@inline _state_cols(J::StaticArray, ::SVector{nx}) where nx = J[:, SOneTo(nx)]
@inline _state_cols(J, x) = J[:, 1:length(x)]
@inline _noise_cols(J::StaticArray, ::SVector{nx}, ::SVector{nw}) where {nx,nw} = J[:, StaticArrays.SUnitRange{nx+1,nw}()]
@inline _noise_cols(J, x, w0) = J[:, length(x)+1:length(x)+length(w0)]

@inline _call_augmented(f, z, x, ::Nothing, u, p, t) = f(z, u, p, t)
@inline _call_augmented(f, z, x, w0, u, p, t) = f(_state_rows(z, x), u, p, t, _noise_rows(z, x, w0))
_augmented_jacobian(f, w0) = DefaultJacobian((x, u, p, t) -> ForwardDiff.jacobian(z -> _call_augmented(f, z, x, w0, u, p, t), _augment(x, w0)))

@inline _noise_covariance(R1, ::Nothing) = nothing
@inline _noise_covariance(R1, ::SVector{nw}) where nw = SMatrix{nw,nw}(R1)
@inline _noise_covariance(R1, w0) = R1

# blockdiag(R, Rw)*V and J*blockdiag(R, Rw)*J'
@inline _covariance_times(R, ::Nothing, V, x, w0) = R*V
@inline _covariance_times(R, Rw, V, x, w0) = [R*_state_rows(V, x); Rw*_noise_rows(V, x, w0)]
@inline _propagate_covariance(J, R, ::Nothing, x, w0) = J*R*J'
@inline function _propagate_covariance(J, R, Rw, x, w0)
    Jx = _state_cols(J, x)
    Jw = _noise_cols(J, x, w0)
    Jx*R*Jx' + Jw*Rw*Jw'
end

# Center point followed by m + s*G[:, j] and m - s*G[:, j], as a tuple for static arrays and as a vector otherwise
@inline function _directional_points(m, G::SMatrix{<:Any,nxn}, s) where nxn
    ntuple(Val(2nxn + 1)) do i
        i == 1 ? m : i <= nxn + 1 ? m + s*G[:, i-1] : m - s*G[:, i-1-nxn]
    end
end
function _directional_points(m, G, s)
    nxn = size(G, 2)
    [i == 1 ? m : i <= nxn + 1 ? m + s*G[:, i-1] : m - s*G[:, i-1-nxn] for i in 1:2nxn+1]
end

@inline _outer_points(Y::Tuple) = Base.tail(Y)
_outer_points(Y::AbstractVector) = @view Y[2:end]

@inline _symmetric_differences(Y::Tuple, ::SMatrix{<:Any,nxn}) where nxn = hcat(ntuple(i -> Y[1+i] - Y[1+nxn+i], Val(nxn))...)
_symmetric_differences(Y, G) = (nxn = size(G, 2); reduce(hcat, [Y[1+i] - Y[1+nxn+i] for i in 1:nxn]))

# Weighted mean and covariance of the propagated points. The mean is computed from deviations from the center point,
# which avoids the cancellation of large terms when the spread is small. If the center weight of the covariance is negative,
# the equivalent expression in terms of the same deviations is used for the covariance, for the same reason
@inline function _directional_moments(Y, W)
    Yo = _outer_points(Y)
    δ = W.wmi*sum(y -> y - Y[1], Yo)
    m = Y[1] + δ
    if W.wc < 0
        c = W.wc + length(Yo)*W.wci - 2*W.wci/W.wmi
        return m, W.wci*sum(y -> (y - Y[1])*(y - Y[1])', Yo) + c*δ*δ'
    end
    m, W.wc*(Y[1] - m)*(Y[1] - m)' + W.wci*sum(y -> (y - m)*(y - m)', Yo)
end

# G such that G*G' = R*V*inv(V'*R*V)*V'*R, i.e., the part of R that is correlated with V'x, and the Cholesky factor of V'*R*V
@inline function _directional_factor(RV, V, t)
    S = symmetrize(V'*RV)
    F = cholesky(Symmetric(S); check = false)
    issuccess(F) || throw_factorization_failure(F, "covariance of the nonlinear directions V'x", t, "V'*R*V", S)
    RV/F.U, F.U
end

# J*P with P = I - R*V*inv(V'*R*V)*V'. The covariance conditioned on V'x is P*R*P', and P*R = P*R*P'. This form is positive
# semidefinite also in the presence of rounding errors, in contrast to R - G*G'
@inline _project(J, G, U, V) = J - (J*(G/U'))*V'

@inline function _directional_propagate(f, Ajac, x, w0, R, Rw, G, U, V, W, u, p, t)
    Y = map(zi -> _call_augmented(f, zi, x, w0, u, p, t), _directional_points(_augment(x, w0), G, sqrt(W.W)))
    m, S = _directional_moments(Y, W)
    if size(G, 1) > size(G, 2)
        J = get_mat(Ajac, x, u, p, t)
        S = S + _propagate_covariance(_project(J, G, U, V), R, Rw, x, w0)
    end
    m, S
end

@inline function _directional_propagate(f::PartiallyLinearDynamics, ::Nothing, x, w0, R, Rw, G, U, V, W, u, p, t)
    A = get_mat(f.A, x, u, p, t)
    B = get_mat(f.B, x, u, p, t)
    s = sqrt(W.W)
    D = map(zi -> _call_augmented(f.d, zi, x, w0, u, p, t), _directional_points(_augment(x, w0), G, s))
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
- `measurement`: The out-of-place measurement function ``g`` of the full state, `measurement(x, u, p, t)`.
- `R2`: Covariance matrix of the measurement noise, or a function `(x, u, p, t) -> R2`.
- `ny`: Number of outputs.
- `V`: Matrix of size `nx × nxn` with linearly independent columns, or a function `(x, u, p, t) -> V` that is evaluated at the mean of the state estimate. The directions are those that enter the measurement function nonlinearly, they are in general different from the directions of the dynamics. The matrix `V'R*V` must be positive definite, where `R` is the covariance matrix of the state estimate.
- `Cjac`: Jacobian of `measurement` with respect to the state, a function `(x, u, p, t) -> C`, or a matrix. It is only used along directions orthogonal to the columns of `V`, terms that depend on `V'x` may thus be omitted. The default is to use ForwardDiff.
- `weight_params`: Unscented-transform parameters, see the extended help of [`DirectionalMUKF`](@ref) for the choice when `nxn` is small.
"""
struct DirectionalMeasurementModel{MT,RT,VT,CJ,WP} <: AbstractMeasurementModel
    measurement::MT
    R2::RT
    ny::Int
    V::VT
    Cjac::CJ
    weight_params::WP
end

function DirectionalMeasurementModel(measurement, R2; ny::Int, V, Cjac = nothing, weight_params = TrivialParams())
    has_ip(measurement) && !has_oop(measurement) && throw(ArgumentError("DirectionalMeasurementModel requires an out-of-place measurement function g(x, u, p, t)."))
    if Cjac === nothing
        Cjac = DefaultJacobian((x, u, p, t) -> ForwardDiff.jacobian(x -> measurement(x, u, p, t), x))
    end
    DirectionalMeasurementModel(measurement, R2, ny, V, Cjac, weight_params)
end

isinplace(::DirectionalMeasurementModel) = false
has_oop(::DirectionalMeasurementModel) = true

function output_moments(kf, model::DirectionalMeasurementModel, u, p, t, R2)
    (; x, R) = kf
    V = get_mat(model.V, x, u, p, t)
    G, U = _directional_factor(R*V, V, kf.t)
    W = UKFWeights(model.weight_params, size(V, 2), eltype(x))
    s = sqrt(W.W)
    Y = map(xi -> model.measurement(xi, u, p, t), _directional_points(x, G, s))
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

function predict!(kf::DirectionalMUKF, u, p = parameters(kf), t::Real = index(kf)*kf.Ts; R1 = get_mat(kf.R1, kf.x, u, p, t))
    (; x, R, w0) = kf
    Rw = _noise_covariance(R1, w0)
    V = get_mat(kf.V, x, u, p, t)
    G, U = _directional_factor(_covariance_times(R, Rw, V, x, w0), V, kf.t)
    W = UKFWeights(kf.weight_params, size(V, 2), eltype(x))
    m, S = _directional_propagate(kf.dynamics, kf.Ajac, x, w0, R, Rw, G, U, V, W, u, p, t)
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

function sample_state(kf::DirectionalMUKF, x, u, p = parameters(kf), t = index(kf)*kf.Ts; noise = true)
    if kf.w0 !== nothing
        w = noise ? rand(SimpleMvNormal(get_mat(kf.R1, x, u, p, t))) : copy(kf.w0)
        return kf.dynamics(x, u, p, t, w)
    end
    xp = kf.dynamics(x, u, p, t)
    noise ? xp .+ rand(SimpleMvNormal(get_mat(kf.R1, x, u, p, t))) : xp
end
function sample_measurement(kf::DirectionalMUKF, x, u, p = parameters(kf), t = index(kf)*kf.Ts; noise = true)
    y = measurement(kf)(x, u, p, t)
    noise ? y .+ rand(SimpleMvNormal(get_mat(kf.measurement_model.R2, x, u, p, t))) : y
end
