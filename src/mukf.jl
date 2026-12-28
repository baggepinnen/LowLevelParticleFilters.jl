
"""
    MUKFCorrectCache

Cache for correction step arrays in MUKF to avoid allocations.

# Fields:
- `X_full`: Vector of full state vectors [xn; xl] per sigma point
- `Cl_matrices`: Vector of Cl measurement matrices per sigma point, not used when `shared_Cl = true`
- `y_temp`: Temporary vector for in-place measurement function
"""
struct MUKFCorrectCache{XF, CL, YT}
    X_full::XF
    Cl_matrices::CL
    y_temp::YT
end

"""
    MUKFCorrectCache(x_proto, Cl_proto, y_proto, ns, static)

Create correction cache with proper types.

# Arguments:
- `x_proto`: Prototype full state vector [xn; xl] (nx-dimensional)
- `Cl_proto`: Prototype Cl matrix (ny × nxl)
- `y_proto`: Prototype measurement vector (ny-dimensional)
- `ns`: Number of sigma points (2*nxn + 1)
- `static`: Whether to use static arrays
"""
function MUKFCorrectCache(x_proto, Cl_proto, y_proto, ns, static::Bool, IPM)
    if static
        # For static arrays, create mutable static arrays to allow in-place operations
        X_full = [SVector{length(x_proto)}(x_proto) for _ in 1:ns]
        Cl_matrices = [SMatrix{size(Cl_proto,1), size(Cl_proto,2)}(Cl_proto) for _ in 1:ns]
        y_temp = IPM ? similar(y_proto) : SVector{length(y_proto)}(y_proto)
    else
        # For regular arrays, use similar
        X_full = [similar(x_proto) for _ in 1:ns]
        Cl_matrices = [similar(Cl_proto) for _ in 1:ns]
        y_temp = similar(y_proto)
    end
    MUKFCorrectCache(X_full, Cl_matrices, y_temp)
end

"""
    MUKFPredictCache

Cache for prediction step arrays in MUKF to avoid allocations.

# Fields:
- `Y`: Vector of full state vectors [xn; xl] per sigma point
- `G_matrices`: Vector of G matrices [An; Al] per sigma point, not used when `shared_A = true`
- `xp`: Temporary vector for in-place dynamics function
"""
struct MUKFPredictCache{Y_VEC, G_MAT, XP}
    Y::Y_VEC
    G_matrices::G_MAT
    xp::XP
end

"""
    MUKFPredictCache(x_full_proto, G_proto, xp_proto, ns, static)

Create prediction cache with proper types.

# Arguments:
- `x_full_proto`: Prototype full state vector [xn; xl] (nx-dimensional)
- `G_proto`: Prototype G matrix [An; Al] (nx × nxl)
- `xp_proto`: Prototype xn vector for in-place dynamics (nxn-dimensional)
- `ns`: Number of sigma points (2*nxn + 1)
- `static`: Whether to use static arrays
"""
function MUKFPredictCache(x_full_proto, G_proto, xp_proto, ns, static::Bool)
    if static
        # For static arrays, create mutable static arrays
        Y = [SVector{length(x_full_proto)}(x_full_proto) for _ in 1:ns]
        G_matrices = [SMatrix{size(G_proto,1), size(G_proto,2)}(G_proto) for _ in 1:ns]
        xp = SVector{length(xp_proto)}(xp_proto)
    else
        # For regular arrays
        Y = [similar(x_full_proto) for _ in 1:ns]
        G_matrices = [similar(G_proto) for _ in 1:ns]
        xp = similar(xp_proto)
    end
    MUKFPredictCache(Y, G_matrices, xp)
end

"""
    LinearizedDynamics(f)

Discrete-time dynamics ``x_{k+1} = f(x_k, u_k, p, t)`` of the full state for the [`MUKF`](@ref), where `f` is not required to be affine in the linear substate ``x^l``.

The MUKF requires dynamics that are affine in ``x^l`` given the nonlinear substate ``x^n``. A conditionally linear continuous-time model in general loses this property when it is discretized with an accurate integrator, such as the RK4 method. When the dynamics are wrapped in `LinearizedDynamics`, the MUKF evaluates `f` for each sigma point ``x^n_i`` at the full state composed of ``x^n_i`` and the conditional mean ``\\bar x^l_i`` of ``x^l`` given ``x^n_i``, and replaces the matrix ``A(x^n_i)`` by the Jacobian of `f` with respect to ``x^l`` at this point, computed with ForwardDiff. The propagated sigma points thus coincide with `f`, and the linearization only affects the propagation of the conditional covariance of ``x^l``. The linearization is exact when `f` is affine in ``x^l``, otherwise the resulting error is, to leading order, proportional to the conditional covariance of ``x^l``. The MUKF can thus also be used for dynamics that are not conditionally linear, in which case the nonlinearity with respect to ``x^l`` is handled by linearization, similar to an extended Kalman filter. The measurement model must still be affine in ``x^l``.

`f` must be an out-of-place function `f(x, u, p, t)` of the full state `x`, with the state variables ordered according to the arguments `n_inds` and `l_inds` of the MUKF. The argument `A` of the MUKF is omitted when `LinearizedDynamics` is used.

# Example
```julia
using SeeToDee
discrete_dynamics = SeeToDee.Rk4(continuous_dynamics, Ts) # continuous_dynamics(x, u, p, t) returns ẋ
mukf = MUKF(; dynamics = LinearizedDynamics(discrete_dynamics), nl_measurement_model, Cl, R1, d0, nxn, nu, ny, Ts)
```
"""
struct LinearizedDynamics{F}
    f::F
end

"""
    linearize_dynamics(ld::LinearizedDynamics, x, xl, Ml, u, p, t)

Return the value of the dynamics at the full state `x`, and the Jacobian of the dynamics with respect to the linear substate at `xl`, the linear substate of `x`. The matrix `Ml` places the linear substate in the full state.
"""
function linearize_dynamics(ld::LinearizedDynamics, x, xl, Ml, u, p, t)
    J = ForwardDiff.jacobian(xli -> ld.f(x + Ml * (xli - xl), u, p, t), xl)
    ld.f(x, u, p, t), J
end

"""
    state_permutation(n_inds, l_inds)

Index vector `perm` such that `[xn; xl][perm]` is the full state. Returns `nothing` if the index vectors are not static arrays.
"""
function state_permutation(n_inds::SVector, l_inds::SVector)
    inds = [n_inds; l_inds]
    SVector(ntuple(Val(length(inds))) do i
        k = 0
        for j in eachindex(inds)
            k = ifelse(inds[j] == i, j, k)
        end
        k
    end)
end
state_permutation(n_inds, l_inds) = nothing

"""
    assemble_state(f::MUKF, prototype, perm, xn, xl)

Assemble the full state from the nonlinear substate `xn` and the linear substate `xl`, according to the indices `f.n_inds` and `f.l_inds`. The array type of the result is that of `prototype`, and `perm` is the result of [`state_permutation`](@ref).
"""
assemble_state(f, ::SVector, perm::SVector, xn::SVector, xl::SVector) = [xn; xl][perm] # A mutable temporary would be allocated on the heap when bounds checks are enabled

function assemble_state(f, prototype, perm, xn, xl)
    x = similar(prototype, promote_type(eltype(xn), eltype(xl)))
    x[f.n_inds] = xn
    x[f.l_inds] = xl
    x isa MVector ? SVector(x) : x
end

"""
    MUKF(; dynamics, nl_measurement_model::RBMeasurementModel, A, Cl, R1, d0, nxn, nu, ny, Ts=1.0, p=NullParameters(), weight_params=TrivialParams(), names=default_names(length(d0.μ), nu, ny, "MUKF"), shared_A = A isa Union{AbstractMatrix, AbstractArray{<:Any, 3}}, shared_Cl = Cl isa Union{AbstractMatrix, AbstractArray{<:Any, 3}})

Marginalized Unscented Kalman Filter for mixed linear/nonlinear state-space models.

!!! warning "Experimental"
    This filter is currently considered experimental and the user interface may change in the future without respecting semantic versioning.

This filter combines the Unscented Kalman Filter (UKF) for the nonlinear substate with a standard Kalman filters for the linear substate. This approach provides improved accuracy compared to linearization-based methods while remaining more efficient than standard UKF. This filter is sometimes referred to as a Rao-Blackwellized Unscented Kalman Filter, similar to the [`RBPF`](@ref).

Ref: Morelande, M.R. & Moran, Bill. (2007). An Unscented Transformation for Conditionally Linear Models

# Model structure
The filter assumes dynamics on the form:
```math
\\begin{aligned}
x_{t+1}^n &= d_n(x_t^n, u, p, t) + A_n(x_t^n, u, p, t)\\, x_t^l + w_t^n \\\\
x_{t+1}^l &= d_l(x_t^n, u, p, t) + A_l(x_t^n, u, p, t)\\, x_t^l + w_t^l \\\\
w_t &= \\begin{bmatrix} w_t^n \\\\ w_t^l \\end{bmatrix} &\\sim \\mathcal{N}(0, R_1) \\\\
y_t &= g(x_t^n, u, p, t) + C_l(x_t^n, u, p, t)\\, x_t^l + e_t, \\quad &e_t \\sim \\mathcal{N}(0, R_2)
\\end{aligned}
```

where ``x^n`` is the nonlinear substate and ``x^l`` is the linear substate. This is the **conditionally linear** form from Morelande & Moran (2007), that is, given ``x^n``, the dynamics and measurement models are linear in ``x^l``.

# Arguments

* `dynamics`: Function returning nonlinear contribution to the dynamics `[dn(xn, u, p, t); dl(xn, u, p, t)]`. Control input dependence can be encoded directly in both `dn` and `dl`. Alternatively, a [`LinearizedDynamics`](@ref) containing the discrete-time dynamics of the full state, which the filter linearizes with respect to the linear substate. `A` is omitted in this case.
* `nl_measurement_model`: An instance of [`RBMeasurementModel`](@ref) containing `g` and `R_2`
* `A`: Combined coupling and dynamics matrix/function `[An(xn); Al(xn)]` (nx × nxl). The first nxn rows (An) couple the linear state to the nonlinear state dynamics, and the last nxl rows (Al) define the linear state dynamics matrix. Omitted when `dynamics` is a [`LinearizedDynamics`](@ref).
* `Cl`: Measurement matrix/function `Cl(xn, u, p, t)` for the linear substate
* `R1`: Full process noise covariance matrix (nx × nx) for the combined state [xn; xl] (matrix or function)
* `d0`: Initial normal distribution for the full state [xn; xl] (`LowLevelParticleFilters.SimpleMvNormal`)
* `nxn`: Dimension of the nonlinear substate
* `nu`: Number of inputs
* `ny`: Number of measurements
* `Ts`: Sampling time (default: 1.0)
* `p`: Parameters (default: NullParameters())
* `weight_params`: Unscented transform parameters (default: [`TrivialParams`](@ref), as for the [`UnscentedKalmanFilter`](@ref))
* `names`: A [`SignalNames`](@ref) object that specifies the names of the state, input and output signals, used as labels when plotting filtering solutions.
* `n_inds`: Optional index vector for nonlinear state elements in full state vector (default: `1:nxn`). Allows arbitrary state ordering.
* `l_inds`: Optional index vector for linear state elements in full state vector (default: `nxn+1:nx`). Must be provided together with `n_inds`.
* `shared_A`: If `true`, `A` is the same for all sigma points, i.e., independent of ``x^n``. The prediction step then evaluates `A` and the matrix products that contain `A` once per time step instead of once per sigma point, which reduces the computational cost without changing the result. The default is `true` when `A` is a matrix or a three-dimensional array (time-varying matrix), and `false` when `A` is a function. Set `shared_A = true` when `A` is a function `A(xn, u, p, t)` that depends on `u`, `p` and `t` only. The function is then called with the mean of ``x^n`` as first argument, and the result is incorrect if the function depends on this argument. Must not be `true` when `dynamics` is a [`LinearizedDynamics`](@ref).
* `shared_Cl`: The corresponding option for `Cl`. If `true`, `Cl` is independent of ``x^n``, and the measurement update evaluates `Cl` and the contribution of the conditional covariance of ``x^l`` to the innovation covariance once instead of once per sigma point. The default is `true` when `Cl` is a matrix or a three-dimensional array, and `false` when `Cl` is a function. Set `shared_Cl = true` when `Cl` is a function `Cl(xn, u, p, t)` that depends on `u`, `p` and `t` only. May be combined with [`LinearizedDynamics`](@ref).
"""
mutable struct MUKF{IPD,IPM,DT,MMT,AT,CLT,R1T,D0T,XNT,XT,RT,TS,PARAMS,WP,NT,SPC,SPC2,PRED_C,CORR_C,NINDS,LINDS,LSM,SHA,SHC} <:
               AbstractKalmanFilter

    # Model functions and parameters

    dynamics::DT              # Returns [dₙ(xⁿ, u, p, t); dₗ(xⁿ, u, p, t)] (uncoupled part of dynamics), or a LinearizedDynamics
    nl_measurement_model::MMT # Nonlinear measurement model
    A::AT                     # Combined coupling and dynamics matrix [An; Al] (nx × nxl), nothing for LinearizedDynamics
    Cl::CLT                   # Measurement matrix for linear state

    # Noise covariances and initial distributions

    R1::R1T                   # Full process noise covariance (nx × nx)
    d0::D0T                   # Initial distribution for full state [xn; xl]

    # Sigma point caches

    sigma_point_cache::SPC            # For predict step (sigma points only)
    correct_sigma_point_cache::SPC2   # For correct step (sigma points and Y_meas)
    predict_cache::PRED_C             # For predict step (Y, G_matrices, xp)
    correct_cache::CORR_C             # For correct step (X_full, Cl_matrices, y_temp)
    xn_sigma_points::Vector{XNT}      # Current sigma points for xn (for cross-covariance)

    # Current state estimates

    x::XT                     # Full state vector [xn; xl]
    R::RT                     # Joint covariance matrix [xn; xl]
    n_inds::NINDS             # Index vector for nonlinear state (1:nxn)
    l_inds::LINDS             # Index vector for linear state (nxn+1:nxn+nxl)

    # Precomputed matrices for efficiency

    linear_state_mapping::LSM # Matrix M (nx × nxl) such that M*term places term rows at l_inds positions

    # Metadata

    t::Int
    Ts::TS
    nu::Int
    ny::Int
    p::PARAMS
    weight_params::WP
    names::NT
    shared_A::SHA             # Val(true) if A is independent of xn, and thus equal for all sigma points, otherwise Val(false)
    shared_Cl::SHC            # Val(true) if Cl is independent of xn, otherwise Val(false)
end

function MUKF{IPD,IPM}(;
    dynamics,
    nl_measurement_model::RBMeasurementModel,
    A = nothing,
    Cl,
    R1,
    d0,
    nu,
    ny,
    nxn::Int,
    Ts = 1.0,
    p = NullParameters(),
    weight_params = TrivialParams(),
    names = default_names(length(d0.μ), nu, ny, "MUKF"),
    n_inds = nothing,
    l_inds = nothing,
    shared_A::Bool = A isa Union{AbstractMatrix, AbstractArray{<:Any, 3}},
    shared_Cl::Bool = Cl isa Union{AbstractMatrix, AbstractArray{<:Any, 3}},
) where {IPD,IPM}

    if dynamics isa LinearizedDynamics
        A === nothing || throw(ArgumentError("The argument A must be omitted when the dynamics is a LinearizedDynamics, the filter computes the Jacobian with respect to the linear substate."))
        IPD && throw(ArgumentError("LinearizedDynamics requires out-of-place dynamics."))
        shared_A && throw(ArgumentError("shared_A = true cannot be combined with LinearizedDynamics, the Jacobian with respect to the linear substate is computed for each sigma point."))
    else
        A === nothing && throw(ArgumentError("The argument A is required unless the dynamics is a LinearizedDynamics."))
    end

    nx = length(d0.μ)
    nxl = nx - nxn

    # Determine element type
    T = eltype(d0)

    # Number of sigma points (2*nxn + 1)
    L = nxn
    ns = 2*L + 1

    # Decide if we should use static arrays. The caches contain vectors of the full state and matrices of size nx × nxl,
    # the decision is therefore based on the full state dimension rather than on the dimension of the sigma points
    static = !(IPD || nx > 50)

    # Create sigma point cache for predict
    sigma_point_cache = SigmaPointCache{T}(nxn, 0, nxn, L, static)

    # Create sigma point cache for correct (x0: xn sigma points, x1: Y_meas)
    correct_sigma_point_cache = SigmaPointCache{T}(nxn, 0, ny, L, static)

    # Initialize state estimates from unified d0
    x0 = convert_x0_type(d0.μ)  # Full state vector

    # Create index vectors for partitioning (needed before using xn0)
    # We'll temporarily create these to extract xn0, then recreate with proper type below
    n_inds_temp = 1:nxn
    l_inds_temp = nxn+1:nx
    xn0 = x0[n_inds_temp]

    # Create prototypes for correct cache initialization
    x_proto = x0  # Full state prototype (nx-dimensional)

    # Get Cl prototype - need to evaluate at initial state
    Cl_proto = get_mat(Cl, xn0, zeros(T, nu), p, T(0))  # ny × nxl matrix

    # Create y prototype
    if static && ny <= 50
        y_proto = @SVector zeros(T, ny)
    else
        y_proto = zeros(T, ny)
    end

    # Create correction cache for MUKF-specific arrays
    correct_cache = MUKFCorrectCache(x_proto, Cl_proto, y_proto, ns, static, IPM)

    # Initialize joint covariance from unified d0
    R0 = convert_cov_type(R1, d0.Σ)  # Use R1 as type reference

    # Create or validate index vectors for state partitioning
    if isnothing(n_inds) && isnothing(l_inds)
        # Default: sequential ordering [xn; xl]
        if R0 isa StaticArray
            n_inds = SVector{nxn}(1:nxn)
            l_inds = SVector{nxl}((1:nxl) .+ nxn)
        else
            n_inds = 1:nxn
            l_inds = nxn+1:nx
        end
    else
        # Custom indices provided - validate them
        if isnothing(n_inds) || isnothing(l_inds)
            error("Both n_inds and l_inds must be provided together, or neither")
        end

        # Validate dimensions
        length(n_inds) == nxn || error("n_inds must have length nxn=$nxn, got $(length(n_inds))")
        length(l_inds) == nxl || error("l_inds must have length nxl=$nxl, got $(length(l_inds))")

        # Validate no overlap and complete coverage
        all_inds = sort([collect(n_inds); collect(l_inds)])
        all_inds == 1:nx || error("n_inds and l_inds must together cover exactly indices 1:$nx without overlap")

        # Convert to appropriate type (SVector if R0 is static for type stability)
        if R0 isa StaticArray
            n_inds = SVector{nxn}(n_inds)
            l_inds = SVector{nxl}(l_inds)
        else
            # Ensure indices are vectors (not ranges) for consistency
            n_inds = collect(n_inds)
            l_inds = collect(l_inds)
        end
    end

    # Compute linear state mapping matrix for efficient cross-covariance correction
    # M is nx × nxl where M[i,j] = 1 if i == l_inds[j], else 0
    # This allows computing bigterm = M * term to place term rows at l_inds positions
    linear_state_mapping = zeros(T, nx, nxl)
    for (j, i) in enumerate(l_inds)
        linear_state_mapping[i, j] = one(T)
    end
    if R0 isa StaticArray
        linear_state_mapping = SMatrix{nx, nxl, T}(linear_state_mapping)
    end

    # Create predict cache for dynamics transformation
    x_full_proto = x_proto  # nx-dimensional (same as x_proto)
    G_proto = if dynamics isa LinearizedDynamics
        linearize_dynamics(dynamics, x0, x0[l_inds], linear_state_mapping, zeros(T, nu), p, T(0))[2]
    else
        get_mat(A, xn0, zeros(T, nu), p, T(0))  # nx×nxl matrix (already concatenated [An; Al])
    end
    xp_proto = x0  # nx-dimensional (full state) - dynamics returns [dn; dl]
    predict_cache = MUKFPredictCache(x_full_proto, G_proto, xp_proto, ns, static)

    # Initialize sigma points (will be updated in predict!/correct!)
    # Extract nonlinear part of R0 for sigma point generation
    Rn0 = R0[n_inds, n_inds]
    xn_sigma_points = [copy(xn0) for _ = 1:ns]
    sigmapoints!(xn_sigma_points, xn0, Rn0, weight_params)

    MUKF{
        IPD,
        IPM,
        typeof(dynamics),
        typeof(nl_measurement_model),
        typeof(A),
        typeof(Cl),
        typeof(R1),
        typeof(d0),
        typeof(xn0),
        typeof(x0),
        typeof(R0),
        typeof(Ts),
        typeof(p),
        typeof(weight_params),
        typeof(names),
        typeof(sigma_point_cache),
        typeof(correct_sigma_point_cache),
        typeof(predict_cache),
        typeof(correct_cache),
        typeof(n_inds),
        typeof(l_inds),
        typeof(linear_state_mapping),
        Val{shared_A},
        Val{shared_Cl},
    }(
        dynamics,
        nl_measurement_model,
        A,
        Cl,
        R1,
        d0,
        sigma_point_cache,
        correct_sigma_point_cache,
        predict_cache,
        correct_cache,
        xn_sigma_points,
        x0,
        R0,
        n_inds,
        l_inds,
        linear_state_mapping,
        0,
        Ts,
        nu,
        ny,
        p,
        weight_params,
        names,
        Val(shared_A),
        Val(shared_Cl),
    )

end

# Convenience constructor

MUKF(args...; kwargs...) = MUKF{false,false}(args...; kwargs...)

function Base.show(io::IO, mukf::MUKF{IPD,IPM}) where {IPD,IPM}
    println(io, "MUKF{$IPD,$IPM}")
    println(io, "  Inplace dynamics: $IPD")
    println(io, "  Inplace measurement: $IPM")
    nxn = length(mukf.n_inds)
    nxl = length(mukf.l_inds)
    println(io, "  nxn: $nxn (nonlinear state)")
    println(io, "  nxl: $nxl (linear state)")
    println(io, "  nx: $(nxn + nxl)")
    println(io, "  nu: $(mukf.nu)")
    println(io, "  ny: $(mukf.ny)")
    println(io, "  Ts: $(mukf.Ts)")
    println(io, "  t: $(mukf.t)")
    println(io, "  weight_params: $(typeof(mukf.weight_params))")
    for field in fieldnames(typeof(mukf))
        field in (:ny, :nu, :Ts, :t, :nxn, :nxl, :weight_params) && continue
        if field in (:nl_measurement_model, :sigma_point_cache, :correct_sigma_point_cache, :predict_cache, :correct_cache, :A, :Cl, :xn_sigma_points, :x, :R, :n_inds, :l_inds, :linear_state_mapping)
            println(io, "  $field: $(fieldtype(typeof(mukf), field))")
        else
            println(io, "  $field: $(repr(getfield(mukf, field), context=:compact => true))")
        end
    end
end

# Convenience accessors

state(f::MUKF) = f.x
covariance(f::MUKF) = f.R
parameters(f::MUKF) = f.p
particletype(f::MUKF) = typeof(f.x)
covtype(f::MUKF) = typeof(f.R)

function Base.getproperty(f::MUKF, s::Symbol)
    s ∈ fieldnames(typeof(f)) && return getfield(f, s)
    if s === :nx
        return length(getfield(f, :x))
    elseif s === :xn
        return getfield(f, :x)[getfield(f, :n_inds)]
    elseif s === :xl
        return getfield(f, :x)[getfield(f, :l_inds)]
    elseif s === :R2
        return getfield(f, :nl_measurement_model).R2.Σ
    else
        throw(ArgumentError("$(typeof(f)) has no property named $s"))
    end
end


"""
xl_cov(f::MUKF)
Extract the marginal covariance of the linear substate from joint covariance R.
"""
function xl_cov(f::MUKF)
    return f.R[f.l_inds, f.l_inds]
end

"""
xl_cross_cov(f::MUKF)
Extract cross-covariance between xn and xl from joint covariance R.
"""
function xl_cross_cov(f::MUKF)
    return f.R[f.n_inds, f.l_inds]
end

function reset!(f::MUKF, d0 = f.d0)
    @bangbang f.x .= d0.μ
    @bangbang f.R .= d0.Σ
    # Extract nonlinear part for sigma points
    # xn0 = d0.μ[f.n_inds]
    # Rn0 = d0.Σ[f.n_inds, f.n_inds]
    # sigmapoints!(f.xn_sigma_points, xn0, Rn0, f.weight_params)
    f.t = 0
    f
end

# --- Helper functions for MUT (Marginalized Unscented Transform) ---


"""
    partition_cov(P, n_inds, l_inds)

Partition joint covariance P into blocks: Pnn, Pnl, Pln, Pll using index vectors.

# Arguments:
- `P`: Joint covariance matrix [nxn+nxl × nxn+nxl]
- `n_inds`: Index vector for nonlinear state (1:nxn), SVector if P is static
- `l_inds`: Index vector for linear state (nxn+1:nxn+nxl), SVector if P is static
"""
@views @inline function partition_cov(P, n_inds, l_inds)
    Pnn = P[n_inds, n_inds]
    Pnl = P[n_inds, l_inds]
    Pln = P[l_inds, n_inds]
    Pll = P[l_inds, l_inds]
    return Pnn, Pnl, Pln, Pll
end

"""
    cond_linear_params(Pnn, Pnl, Pln, Pll)

Compute conditional Gaussian parameters:
- L = Pln * inv(Pnn): regression matrix
- Γ = Pll - Pln * inv(Pnn) * Pnl: conditional covariance

For joint Gaussian [xn; xl] ~ N(μ, P), the conditional distribution is:
xl | xn ~ N(μl + L*(xn - μn), Γ)
"""
function cond_linear_params(Pnn, Pnl, Pln, Pll)
    # Compute L = Pln * inv(Pnn) stably using linear solve
    PC = cholesky(Symmetric(Pnn))
    L = Pln / PC
    # Compute conditional covariance
    Γ = Pll - Pln * (PC \ Pnl)
    return L, Γ
end

"""
    blockdiag(A, B)

Create block diagonal matrix [A 0; 0 B]
"""
function blockdiag(A::StaticMatrix{m,n}, B::StaticMatrix{p,q}) where {m,n,p,q}
    T = promote_type(eltype(A), eltype(B))
    return [[A zeros(SMatrix{m,q,T})]; [zeros(SMatrix{p,n,T}) B]]
end

function blockdiag(A::AbstractMatrix, B::AbstractMatrix)
    m, n = size(A)
    p, q = size(B)
    C = zeros(eltype(A), m+p, n+q)
    C[1:m, 1:n] = A
    C[m+1:end, n+1:end] = B
    return C
end

"""
    uncoupled_dynamics(f::MUKF, xn, u, p, t)

Evaluate the part `[dn; dl]` of the dynamics that does not depend on the linear substate. For in-place dynamics, the returned array is a cache that is overwritten by the next call.
"""
uncoupled_dynamics(f::MUKF{false}, xn, u, p, t) = f.dynamics(xn, u, p, t)

function uncoupled_dynamics(f::MUKF{true}, xn, u, p, t)
    xp = f.predict_cache.xp
    xp .= 0
    f.dynamics(xp, xn, u, p, t)
    xp
end

"""
    uncoupled_measurement(f::MUKF, xn, u, p, t)

Evaluate the part `g(xn, u, p, t)` of the measurement that does not depend on the linear substate. For an in-place measurement function, the returned array is a cache that is overwritten by the next call.
"""
uncoupled_measurement(f::MUKF{<:Any,false}, xn, u, p, t) = f.nl_measurement_model.measurement(xn, u, p, t)

function uncoupled_measurement(f::MUKF{<:Any,true}, xn, u, p, t)
    y = f.correct_cache.y_temp
    f.nl_measurement_model.measurement(y, xn, u, p, t)
    y
end

# --- MUT-based predict and correct functions ---

function predict!(
    f::MUKF{IPD},
    u = zeros(f.nu),
    p = parameters(f),
    t::Real = index(f)*f.Ts;
    R1 = get_mat(f.R1, f.x, u, p, t),
) where {IPD}
    nxn = length(f.n_inds)
    nxl = length(f.l_inds)
    nx = nxn + nxl
    # Get process noise covariance (full state)
    
    
    # Extract conditional parameters from current joint covariance
    Pnn, Pnl, Pln, Pll = partition_cov(f.R, f.n_inds, f.l_inds)
    L, Γ_curr = cond_linear_params(Pnn, Pnl, Pln, Pll)
    
    # Current means
    μn = f.x[f.n_inds]
    μl = f.x[f.l_inds]
    
    # Generate sigma points for nonlinear state only
    sp = f.sigma_point_cache.x0
    sigmapoints!(sp, μn, Pnn, f.weight_params)
    W = UKFWeights(f.weight_params, nxn)
    
    # Transform sigma points through dynamics
    # Yi = d(sp[i], u) + A_i*νB_i
    # where A_i = [An_i; Al_i] and νB_i = μl + L*(sp[i] - μn) is the conditional mean of xl given xn=sp[i]
    
    # Use cached arrays (no allocations!)
    Y = f.predict_cache.Y
    G_matrices = f.predict_cache.G_matrices

    if f.shared_A isa Val{true}
        # A_i = A for all sigma points, the products A*μl and A*L are thus common to all Yi
        A = get_mat(f.A, sp[1], u, p, t)
        Aμl = A * μl
        AL = A * L
        for i in eachindex(Y, sp)
            Y[i] = uncoupled_dynamics(f, sp[i], u, p, t) .+ Aμl .+ AL * (sp[i] .- μn)
        end
    elseif f.dynamics isa LinearizedDynamics
        # Linearize the full-state dynamics with respect to xl around the conditional mean νB,
        # such that Yi = d_i + A_i*νB equals the dynamics evaluated at [sp[i]; νB]
        perm = state_permutation(f.n_inds, f.l_inds)
        for i in eachindex(Y, sp, G_matrices)
            νB = μl .+ L * (sp[i] .- μn)
            x_i = assemble_state(f, f.x, perm, sp[i], νB)
            Y[i], G_matrices[i] = linearize_dynamics(f.dynamics, x_i, νB, f.linear_state_mapping, u, p, t)
        end
    else
        for i in eachindex(Y, sp, G_matrices)
            # Get state-dependent matrix A = [An; Al]
            A_i = get_mat(f.A, sp[i], u, p, t)
            G_matrices[i] = A_i
            # Conditional mean of xl given xn=sp[i]
            νB = μl .+ L * (sp[i] .- μn)
            # Add coupling: x' = d(xn, u) + A*xl
            Y[i] = uncoupled_dynamics(f, sp[i], u, p, t) .+ A_i * νB
        end
    end

    # Compute predicted mean
    μ_pred = zero(Y[1])
    @inbounds for i in eachindex(Y)
        w = i == 1 ? W.wm : W.wmi
        μ_pred = μ_pred .+ w .* Y[i]
    end

    # Compute spread covariance from transformed sigma points
    P_spread = zero(f.R)
    @inbounds for i in eachindex(Y)
        w = i == 1 ? W.wc : W.wci
        δ = Y[i] .- μ_pred
        P_spread = P_spread .+ w .* (δ * δ')
    end

    if f.shared_A isa Val{true}
        # The weighted average of A_i is A and Cov[A_i Γ^(1/2)] = 0
        G = one(W.wm) .* convert(eltype(G_matrices), A) # Same type and precision as in the general case below
        P_analytic = G * Γ_curr * G'
    else
        # Compute weighted average of G matrices for analytic term
        G_avg = zero(G_matrices[1])
        @inbounds for i in eachindex(G_matrices)
            w = i == 1 ? W.wm : W.wmi
            G_avg = G_avg .+ w .* G_matrices[i]
        end

        # Analytic MUT term E[G Γ G'] = Ḡ Γ Ḡ' + Cov[G Γ^(1/2)], where the covariance is approximated
        # with the same weights as the spread covariance
        P_analytic = G_avg * Γ_curr * G_avg'
        @inbounds for i in eachindex(G_matrices)
            w = i == 1 ? W.wc : W.wci
            δG = G_matrices[i] .- G_avg
            P_analytic = P_analytic .+ w .* (δG * Γ_curr * δG')
        end
    end

    # Full predicted covariance (includes process noise)
    P_pred = P_spread .+ P_analytic .+ R1
    P_pred = symmetrize(P_pred)

    # Update state and covariance
    @bangbang f.x .= μ_pred
    @bangbang f.R .= P_pred

    f.t += 1
end

function correct!(
    f::MUKF{IPD,IPM},
    u,
    y,
    p = parameters(f),
    t::Real = index(f)*f.Ts;
    R2 = nothing,
) where {IPD,IPM}
    nxn = length(f.n_inds)
    nxl = length(f.l_inds)
    nx = nxn + nxl
    ny = f.ny

    # Get measurement noise covariance
    R2_mat = if R2 !== nothing
        get_mat(R2, f.x, u, p, t)
    else
        mm_R2 = f.nl_measurement_model.R2
        mm_R2 isa AbstractMatrix ? mm_R2 :
        (mm_R2 isa Function ? mm_R2(f.x[f.n_inds], u, p, t) : mm_R2.Σ)
    end

    # Extract conditional parameters from current joint covariance
    Pnn, Pnl, Pln, Pll = partition_cov(f.R, f.n_inds, f.l_inds)
    L, Γ_curr = cond_linear_params(Pnn, Pnl, Pln, Pll)

    # Current means
    μn = f.x[f.n_inds]
    μl = f.x[f.l_inds]
    μ_full = f.x

    # Generate sigma points for nonlinear state only
    sp = f.sigma_point_cache.x0
    sigmapoints!(sp, μn, Pnn, f.weight_params)
    W = UKFWeights(f.weight_params, nxn)

    # Transform sigma points through measurement model
    # yi = g(sp[i]) + Cl_i*νB_i
    # where νB_i = μl + L*(sp[i] - μn)

    # Use cached arrays (no allocations!)
    Y_meas = f.correct_sigma_point_cache.x1
    X_full = f.correct_cache.X_full
    Cl_matrices = f.correct_cache.Cl_matrices

    if f.shared_Cl isa Val{true}
        Cl = get_mat(f.Cl, sp[1], u, p, t) # Cl_i = Cl for all sigma points
    end

    perm = state_permutation(f.n_inds, f.l_inds)
    @inbounds for i in eachindex(sp, Y_meas, X_full, Cl_matrices)
        νB = μl .+ L * (sp[i] .- μn)

        if f.shared_Cl isa Val{true}
            Cl_i = Cl
        else
            Cl_i = get_mat(f.Cl, sp[i], u, p, t)
            Cl_matrices[i] = Cl_i
        end
        Y_meas[i] = uncoupled_measurement(f, sp[i], u, p, t) .+ Cl_i * νB

        # Store full state vector for cross-covariance
        # Need to construct rather than mutate for SVectors
        if X_full[i] isa StaticArray
            X_full[i] = assemble_state(f, X_full[i], perm, sp[i], νB)
        else
            X_full[i][f.n_inds] .= sp[i]
            X_full[i][f.l_inds] .= νB
        end
    end

    # Compute predicted measurement mean
    yhat = zero(Y_meas[1])
    @inbounds for i in eachindex(Y_meas)
        w = i == 1 ? W.wm : W.wmi
        yhat = yhat .+ w .* Y_meas[i]
    end

    # Compute innovation covariance: S = spread + Cl*Γ*Cl' + R2
    S = zero(R2_mat)
    @inbounds for i in eachindex(Y_meas)
        w = i == 1 ? W.wc : W.wci
        δy = Y_meas[i] .- yhat
        S = S .+ w .* (δy * δy')
    end

    if f.shared_Cl isa Val{true}
        # The weighted average of Cl_i is Cl and Cov[Cl_i Γ^(1/2)] = 0
        Cl_avg = one(W.wm) .* convert(eltype(Cl_matrices), Cl) # Same type and precision as in the general case below
        S = S .+ Cl_avg * Γ_curr * Cl_avg' .+ R2_mat
    else
        # Compute weighted average of Cl matrices for analytic term
        Cl_avg = zero(Cl_matrices[1])
        @inbounds for i in eachindex(Cl_matrices)
            w = i == 1 ? W.wm : W.wmi
            @bangbang Cl_avg .= Cl_avg .+ w .* Cl_matrices[i]
        end

        # Add analytic MUT term E[Cl Γ Cl'] = C̄l Γ C̄l' + Cov[Cl Γ^(1/2)] to innovation covariance
        S = S .+ Cl_avg * Γ_curr * Cl_avg' .+ R2_mat
        @inbounds for i in eachindex(Cl_matrices)
            w = i == 1 ? W.wc : W.wci
            δCl = Cl_matrices[i] .- Cl_avg
            S = S .+ w .* (δCl * Γ_curr * δCl')
        end
    end
    S = symmetrize(S)

    # Compute cross-covariance Σxy with CRITICAL extra term from equation 16
    # Create proper nx x ny matrix prototype from outer product
    δx_proto = X_full[1] .- μ_full
    δy_proto = Y_meas[1] .- yhat
    Σxy = zero(δx_proto * δy_proto')
    @inbounds for i in eachindex(X_full, Y_meas)
        w = i == 1 ? W.wc : W.wci
        δx = X_full[i] .- μ_full
        δy = Y_meas[i] .- yhat
        @bangbang Σxy .+= w .* (δx * δy')
    end

    # Add the missing term from equation 16 in MUT paper
    # This adds Γ*Cl_avg' to the rows corresponding to the linear substate
    term = Γ_curr * Cl_avg'  # nxl × ny matrix
    if Σxy isa SMatrix
        # For static arrays, use precomputed mapping to avoid allocations
        bigterm = f.linear_state_mapping * term  # nx × ny matrix with term rows at l_inds positions
        Σxy = Σxy .+ bigterm
    else
        # For regular arrays, direct indexing is more efficient
        Σxy[f.l_inds, :] .+= term
    end

    # Factorize S and compute Kalman gain
    Sᵪ = cholesky(Symmetric(S), check = false)
    if !issuccess(Sᵪ)
        throw_factorization_failure(Sᵪ, "innovation covariance", f.t, "S", S)
    end
    K = Σxy / Sᵪ

    # Innovation
    innovation = y .- yhat

    # Update full state and covariance
    μ_new = μ_full .+ K * innovation
    P_new = f.R .- K * S * K'
    P_new = symmetrize(P_new)

    # Update state and covariance
    @bangbang f.x .= μ_new
    @bangbang f.R .= P_new

    ll = extended_logpdf(SimpleMvNormal(PDMat(S, Sᵪ)), innovation)
    return (; ll, e = innovation, S, Sᵪ, K) 

end

# Make MUKF callable
(f::MUKF)(u, y, p=parameters(f), t=index(f)*f.Ts) = update!(f, u, y, p, t)


function measurement(f::MUKF)
    function (x, u, p, t)
        xn = x[f.n_inds]
        xl = x[f.l_inds]

        g = f.nl_measurement_model.measurement
        Cl = get_mat(f.Cl, xn, u, p, t)

        return g(xn, u, p, t) .+ Cl * xl
    end
end

function dynamics(f::MUKF)
    f.dynamics isa LinearizedDynamics && return f.dynamics.f
    function (x, u, p, t)
        xn = x[f.n_inds]
        xl = x[f.l_inds]
        # The rows of the dynamics and of A are ordered like the full state
        A_mat = get_mat(f.A, xn, u, p, t)
        return f.dynamics(xn, u, p, t) .+ A_mat * xl
    end
end

# Simulation support
function sample_state(f::MUKF, p=parameters(f); noise=true)
    return noise ? rand(f.d0) : f.d0.μ
end

function sample_state(f::MUKF{IPD}, x, u, p=parameters(f), t=index(f)*f.Ts; noise=true) where IPD

    xn = x[f.n_inds]
    xl = x[f.l_inds]

    if f.dynamics isa LinearizedDynamics
        x_next = f.dynamics.f(x, u, p, t)
    elseif IPD
        A = get_mat(f.A, xn, u, p, t)
        dyn_full = similar(x)
        f.dynamics(dyn_full, xn, u, p, t)
        x_next = dyn_full .+ A * xl
    else
        A = get_mat(f.A, xn, u, p, t)
        dyn_full = f.dynamics(xn, u, p, t)
        x_next = dyn_full .+ A * xl
    end

    if noise
        R1 = get_mat(f.R1, x, u, p, t)
        x_next = x_next .+ rand(SimpleMvNormal(R1))
    end

    return x_next
end

function sample_measurement(f::MUKF, x, u, p=parameters(f), t=index(f)*f.Ts; noise=true)
    g = f.nl_measurement_model.measurement
    xn = x[f.n_inds]
    xl = x[f.l_inds]
    Cl = get_mat(f.Cl, xn, u, p, t)
    y = g(xn, u, p, t) .+ Cl * xl
    if noise
        y = y .+ rand(f.nl_measurement_model.R2)
    end
    return y
end
