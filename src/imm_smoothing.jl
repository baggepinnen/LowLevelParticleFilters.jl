# Fixed-interval smoothing for the IMM filter
#
# Two-filter IMM smoother following
#   R. E. Helmick, W. D. Blair and S. A. Hoffman, "Fixed-interval smoothing for Markovian
#   switching systems," IEEE Transactions on Information Theory, vol. 41, no. 6,
#   pp. 1845-1855, Nov. 1995, doi: 10.1109/18.476310.
#
# Notation (time index k, modes i, j):
#   M_k^j        Mode j is active on the interval (k-1, k], i.e., model j propagates x(k-1) -> x(k).
#                This matches the forward pass of `IMM`, where the model that is corrected at time k
#                is the one that was used in the prediction from k-1 to k.
#   P[i, j]      P(M_{k+1}^j | M_k^i), the mode transition probability matrix, evaluated at time k if it is not constant
#   π_k[j]       P(M_k^j), the prior mode probabilities, π_1 = P'μ0, π_{k+1} = P'π_k
#   x^j(k|k)     Forward filtered estimate conditioned on M_k^j
#   x̂^{b,i}(k)   Backward one-step prediction of x(k) given y(k+1:T), conditioned on M_{k+1}^i

"""
    ssol = smooth(imm::IMM, u, y, p = parameters(imm); t, interact, backward_init = :diffuse, diffuse_scale)
    ssol = smooth(sol::KalmanFilteringSolution, imm::IMM, u = sol.u, y = sol.y, p = parameters(imm); kwargs...)

Fixed-interval smoothing for an [`IMM`](@ref) filter using the two-filter approach of Helmick, Blair and Hoffman (1995). A forward-time IMM filter and a backward-time IMM filter are run over the data, and the smoothed estimate at time `k` is formed by fusing the ``n_m^2`` combinations of forward filtered model-conditioned estimates (conditioned on the mode active on the interval ``(k-1, k]``) and backward predicted model-conditioned estimates (conditioned on the mode active on ``(k, k+1]``), followed by moment matching.

Returns a [`KalmanSmoothingSolution`](@ref) with smoothed (combined) states `xT` and covariances `RT`. The smoothed mode probabilities are available in the field `extraT`, a matrix of size `(n_modes, T)`. The filtered mode probabilities are, like for [`forward_trajectory`](@ref), available in `ssol.extra`.

When called with a filtering solution `sol`, the forward pass is recomputed since the smoother requires the model-conditioned estimates of each individual model, which are not stored by [`forward_trajectory`](@ref).

# Supported models
The backward filter propagates the model-conditioned estimates backwards in time through the inverse of the dynamics, the dynamics of each model must thus be invertible. This is the case for dynamics obtained by exact (zero-order-hold) discretization of a continuous-time linear system, and for dynamics obtained by numerical integration of a continuous-time system with a sufficiently small step size, but not, e.g., for dynamics with a singular Jacobian. The following model types are supported in the IMM:
- [`KalmanFilter`](@ref): The backward prediction is exact.
- [`ExtendedKalmanFilter`](@ref) (including [`IteratedExtendedKalmanFilter`](@ref)): The backward filter uses the linearizations of the dynamics and of the measurement function formed in the forward pass.
- [`UnscentedKalmanFilter`](@ref) with additive dynamics noise (`AUGD = false`): The backward prediction is performed using linearization (ForwardDiff) like for the EKF, while the measurement update uses statistical linearization with the sigma points of the forward pass.

Nonlinear models are thus linearized about the estimates of the forward filter, not about those of the backward filter. The backward filter represents only the information in future measurements, and its mean may be located far from the state when these measurements do not determine all state variables, e.g., close to the end of the data set. As for the Rauch-Tung-Striebel smoother, the accuracy depends on the forward filtered estimates being accurate enough for the linearizations to be valid.

If the transition matrix of the filter is a function `P(x, u, p, t)`, the matrices evaluated in the forward pass are used also in the backward pass. If `P` depends on `x`, this is an approximation, since the information about the state in the mode transitions is neglected.

The forward pass applies the forgetting factor `α` of the individual filters, while the backward pass does not.

# Keyword arguments
- `t`: Time vector, defaults to `range(0, step=imm.Ts, length=length(y))` (or `sol.t`).
- `interact`: Whether or not to run the interaction step in the forward pass. The smoother assumes that the forward filter is an IMM filter, i.e., `interact = true`.
- `backward_init`: How to initialize the backward filter at the final time step `T`.
    - `:diffuse` (default): The backward filter of each mode is initialized with the forward filtered mean and a covariance equal to `diffuse_scale` times the forward filtered covariance, and is then corrected with the measurement `y[T]`. The backward filter thus approximates the likelihood ``p(y_{k+1:T} | x_k)`` rather than a posterior, which avoids double counting the information in `y[1:T]`. With this choice, the smoother reduces to the Rauch-Tung-Striebel smoother when the IMM contains a single [`KalmanFilter`](@ref) or [`ExtendedKalmanFilter`](@ref) with forgetting factor `α = 1`.
    - `:forward`: The backward filter is initialized with the forward filtered model-conditioned estimates at time `T`, as in the description of the algorithm in the EKF/UKF toolbox for Matlab (Hartikainen, Solin & Särkkä). This double counts the information in the forward filtered estimates at the end of the interval, leading to overconfident covariance estimates there.
- `diffuse_scale`: See `backward_init`. The default is `1/sqrt(eps(T))`, where `T` is the floating-point type of the covariance matrices. A larger value reduces the influence of the initialization on the backward filter, but increases the cancellation error in the first measurement update of the backward filter, which leads to indefinite covariance matrices if the scale approaches `1/eps(T)`.

# Backward likelihoods and mode probabilities
The backward filter of mode ``i`` represents the likelihood of the future measurements as ``p(y_{k+1:T} | x_k, M_{k+1}^i) ≈ c_i \\mathcal{N}(x_k; \\hat{x}^{b,i}_k, \\hat{R}^{b,i}_k)``. The mode-dependent normalization constant ``c_i`` is propagated along with the mean and covariance: it accumulates the log-likelihoods of the measurement updates, is divided by ``|\\det A_i|`` (the Jacobian determinant of the dynamics) in each backward prediction, and is initialized such that the likelihood of a diffuse initialization does not depend on the mode. The mixing step of the backward filter for mode ``j`` approximates the mixture ``\\sum_i P_{ji} c_i \\mathcal{N}(x_k; \\hat{x}^{b,i}_k, \\hat{R}^{b,i}_k)`` by a single scaled Gaussian. The mean and covariance are obtained by moment matching with the weights ``P(M_{k+1}^i | M_k^j, y_{1:T})``, i.e., the expected values of the components under the forward filtered density of mode ``j`` at time ``k``, and the normalization constant is chosen such that the expected value of the approximation under the same density is equal to that of the mixture. The forward filtered estimates thus determine which components of the mixture are accurately represented, but do not enter the mean and covariance of the backward filter. No backward mode probabilities or prior mode probabilities are required. The smoothed mode probabilities are computed as
```math
P(M_k^j | y_{1:T}) ∝ μ_{k|k}^j \\sum_i P_{ji} c_i \\mathcal{N}(\\hat{x}^{b,i}_k - x^j_{k|k}; 0, \\hat{R}^{b,i}_k + R^j_{k|k}).
```
Omitting the constants ``c_i``, i.e., using only the Gaussian density in the sum, biases the smoothed mode probabilities towards modes for which the backward predicted covariance is small, and makes them depend on the data even when all measurements are missing.

!!! note "Approximations"
    In addition to the moment-matching approximations made by the forward and backward IMM filters, the backward likelihoods are approximated by scaled Gaussian densities, and the diffuse initialization with a finite `diffuse_scale` introduces an error that decreases with increasing `diffuse_scale`.

# Example
```julia
imm  = IMM([kf1, kf2], P, μ)
ssol = smooth(imm, u, y)
ssol.xT      # Smoothed states
ssol.extraT  # Smoothed mode probabilities (n_modes × T)
ssol.extra   # Filtered mode probabilities (n_modes × T)
```
"""
function smooth(sol::KalmanFilteringSolution, imm::IMM, u::AbstractVector=sol.u, y::AbstractVector=sol.y, p=parameters(imm); t = sol.t, kwargs...)
    smooth(imm, u, y, p; t, kwargs...)
end

function smooth(imm::IMM, u::AbstractVector, y::AbstractVector, p=parameters(imm);
    t = range(0, step=imm.Ts, length=length(y)),
    interact = imm.interact,
    backward_init::Symbol = :diffuse,
    diffuse_scale::Union{Real, Nothing} = nothing,
)
    backward_init ∈ (:diffuse, :forward) || throw(ArgumentError("backward_init must be either :diffuse or :forward, got :$backward_init"))
    for model in imm.models
        _check_imm_smoothing_support(model)
    end
    T = length(y)
    T >= 1 || throw(ArgumentError("Cannot smooth an empty trajectory"))
    sol, fw = _forward_trajectory_imm(imm, u, y, p, t, interact, Val(true))
    (; xp, Rp, xf, Rf, xm, Ps) = fw
    μf = sol.extra
    nm = length(imm.models)
    FT = eltype(μf)
    if diffuse_scale === nothing
        diffuse_scale = 1/sqrt(eps(float(real(eltype(Rf[1][T])))))
    end

    # The backward filter is run on copies of the models so that the state of `imm` after
    # smoothing is the same as after a call to `forward_trajectory`.
    models = deepcopy(imm.models)

    xT = similar(sol.xt)
    RT = similar(sol.Rt)
    μT = similar(μf)
    xT[T] = copy(sol.xt[T])
    RT[T] = copy(sol.Rt[T])
    μT[:, T] .= μf[:, T]

    # Initialization of the backward filter at time T. The backward filter of mode j represents the
    # likelihood p(y_{k:T} | x_k, M_k^j) ≈ c_j N(x_k; xb[j], Rb[j]), logc[j] = log(c_j).
    xb = [copy(xf[j][T]) for j in 1:nm]
    Rb = [copy(Rf[j][T]) for j in 1:nm]
    logc = zeros(FT, nm)
    for j in 1:nm
        if backward_init === :diffuse
            models[j].x = copy(xf[j][T])
            models[j].R = symmetrize(diffuse_scale .* Rf[j][T])
            # The density of the diffuse prior is approximately constant, equal to 1/sqrt(det(2πR)),
            # in the region where the likelihood is large. The likelihood is thus approximately the
            # posterior density times the evidence times sqrt(det(2πR)).
            logc[j] = _half_logdet_2π(models[j].R)
            if !(y[T] === missing || ismissing_measurement(y[T]))
                ll = _imm_backward_correct!(models[j], xp[j][T], Rp[j][T], xf[j][T], u[T], y[T], p, t[T])
                logc[j] += ll
            end
            xb[j] = copy(models[j].x)
            Rb[j] = copy(models[j].R)
        else
            logc[j] = _half_logdet_2π(Rb[j]) # The maximum of the likelihood is 1 for every mode
        end
    end

    XT = eltype(xb)
    RTT = eltype(Rb)
    x̂b = Vector{XT}(undef, nm)          # Backward predictions x̂^{b,i}(k), conditioned on M_{k+1}^i
    R̂b = Vector{RTT}(undef, nm)
    logĉ  = zeros(FT, nm)               # log of the normalization constants of the backward predictions
    xs_ji = Matrix{XT}(undef, nm, nm)   # Fused estimates conditioned on M_k^j and M_{k+1}^i
    Rs_ji = Matrix{RTT}(undef, nm, nm)
    logΛ  = zeros(FT, nm, nm)           # logΛ[j, i] ≈ log p(y_{k+1:T} | M_k^j, M_{k+1}^i, y_{1:k})
    logd  = zeros(FT, nm)
    logμs = zeros(FT, nm)
    W     = zeros(FT, nm, nm)           # W[j, i] = P(M_{k+1}^i | M_k^j, y_{1:T})
    xs    = Vector{XT}(undef, nm)       # Model-conditioned smoothed estimates
    Rs    = Vector{RTT}(undef, nm)

    for k = T-1:-1:1
        P = Ps[k]
        logP = map(Pij -> iszero(Pij) ? oftype(float(Pij), -Inf) : log(Pij), P) # The derivative of log(0) is not finite
        # Backward prediction k+1 -> k through the inverse dynamics of each model
        for i in 1:nm
            x̂b[i], R̂b[i], logabsdetA = _imm_backward_predict(models[i], xb[i], Rb[i], xm[i][k], u[k], p, t[k])
            logĉ[i] = logc[i] - logabsdetA
        end

        # Fusion of forward filtered and backward predicted model-conditioned estimates
        for j in 1:nm, i in 1:nm
            xfj = xf[j][k]
            Rfj = Rf[j][k]
            D   = symmetrize(Rfj + R̂b[i])
            Dc  = cholesky(Symmetric(D))
            Δ   = x̂b[i] - xfj
            # The constant term -n/2*log(2π) is the same for all (i,j) and cancels in the normalizations below
            logΛ[j, i] = logĉ[i] - (dot(Δ, Dc\Δ) + logdet(Dc))/2
            K = Rfj/Dc
            xs_ji[j, i] = xfj + K*Δ
            Rs_ji[j, i] = symmetrize(Rfj - K*Rfj) # = (Rf⁻¹ + R̂b⁻¹)⁻¹
        end

        # Smoothed mode probabilities μT[j, k] ∝ d_j μf[j, k], d_j = ∑_i P[j, i]Λ[j, i]
        for j in 1:nm
            logd[j] = _logsumexp(@views logP[j, :] .+ logΛ[j, :])
            logμs[j] = logd[j] + log(μf[j, k])
        end
        μT[:, k] .= exp.(logμs .- _logsumexp(logμs))

        # Model-conditioned smoothed estimates by moment matching over the mode at k+1, using the
        # conditional mode probabilities P(M_{k+1}^i | M_k^j, y_{1:T}) = P[j, i]Λ[j, i] / d_j
        for j in 1:nm
            if isfinite(logd[j])
                @views W[j, :] .= exp.(logP[j, :] .+ logΛ[j, :] .- logd[j])
            else
                W[j, :] .= P[j, :]
            end
            xs[j], Rs[j] = _moment_match(view(W, j, :), view(xs_ji, j, :), view(Rs_ji, j, :))
        end

        # Combined smoothed estimate
        xT[k], RT[k] = _moment_match(view(μT, :, k), xs, Rs)

        k == 1 && break

        # Backward IMM filter step, results in the backward filtered estimates at time k.
        # The likelihood p(y_{k+1:T} | x_k, M_k^j) = ∑_i P[j, i] p(y_{k+1:T} | x_k, M_{k+1}^i) is
        # approximated by a single scaled Gaussian. The components are weighted by their expected values
        # under the forward filtered density of mode j, i.e., by P(M_{k+1}^i | M_k^j, y_{1:T}), and the
        # scale is chosen such that the expected value of the approximation under the same density equals
        # that of the mixture, d_j = p(y_{k+1:T} | M_k^j, y_{1:k}). Weighting by the integrals of the
        # components instead would change the value of the mixture in the relevant region when the
        # components are diffuse with different covariances.
        for j in 1:nm
            if isfinite(logd[j])
                x0, R0 = _moment_match(view(W, j, :), x̂b, R̂b)
                Dc = cholesky(Symmetric(symmetrize(Rf[j][k] + R0)))
                Δ  = x0 - xf[j][k]
                logcj = logd[j] + (dot(Δ, Dc\Δ) + logdet(Dc))/2
            else # Mode j has no successor mode with nonzero likelihood, let it evolve on its own
                x0, R0 = x̂b[j], R̂b[j]
                logcj = logĉ[j]
            end
            models[j].x = x0
            models[j].R = R0
            if !(y[k] === missing || ismissing_measurement(y[k]))
                ll = _imm_backward_correct!(models[j], xp[j][k], Rp[j][k], xf[j][k], u[k], y[k], p, t[k])
                logcj += ll
            end
            logc[j] = logcj
            xb[j] = copy(models[j].x)
            Rb[j] = copy(models[j].R)
        end
    end
    KalmanSmoothingSolution(sol, xT, RT, μT)
end

# log(sqrt(det(2πR)))
function _half_logdet_2π(R)
    n = size(R, 1)
    (n*log(2*eltype(R)(π)) + logdet(cholesky(Symmetric(R))))/2
end

function _logsumexp(v)
    m = maximum(v)
    isfinite(m) || return m
    m + log(sum(x -> exp(x - m), v))
end

# Moment matching of a Gaussian mixture with weights w, means xs and covariances Rs
function _moment_match(w, xs, Rs)
    x = zero(xs[1])
    for i in eachindex(w, xs)
        iszero(w[i]) && continue
        x = x + w[i]*xs[i]
    end
    R = zero(Rs[1])
    for i in eachindex(w, xs, Rs)
        iszero(w[i]) && continue
        d = xs[i] - x
        R = R + w[i]*(Rs[i] + d*d')
    end
    x, symmetrize(R)
end

const _IMMSmoothableNonlinear = Union{ExtendedKalmanFilter, UnscentedKalmanFilter{<:Any, <:Any, false}}

_check_imm_smoothing_support(::Union{KalmanFilter, _IMMSmoothableNonlinear}) = nothing
_check_imm_smoothing_support(model) = throw(ArgumentError("IMM smoothing is not supported for models of type $(nameof(typeof(model))). Supported model types are KalmanFilter, ExtendedKalmanFilter (including IteratedExtendedKalmanFilter) and UnscentedKalmanFilter with additive dynamics noise (AUGD = false)."))

"""
    x̂, R̂, logabsdetA = _imm_backward_predict(model, x, R, xlin, u, p, t)

Propagate the estimate `x, R` of the state at time `k+1` backwards in time to time `k` through the inverse of the dynamics of `model`. Nonlinear dynamics are replaced by the affine approximation about `xlin`, the state the forward pass propagated from, ``x_{k+1} = f(x_{lin}) + A(x_k - x_{lin}) + w_k`` with ``w_k ∼ N(0, R_1)``. The mean is ``x_{lin} + A^{-1}(x - f(x_{lin}))`` and the covariance is ``A^{-1}(R + R_1)A^{-T}``. `logabsdetA` is ``\\log|\\det A|``.

The approximation must not be formed about the backward estimate: the backward estimate represents the likelihood of the future measurements only, and is arbitrarily far from the state as long as these do not determine all state variables.
"""
function _imm_backward_predict(kf::KalmanFilter, x, R, xlin, u, p, t)
    A  = get_mat(kf.A, xlin, u, p, t)
    R1 = get_mat(kf.R1, xlin, u, p, t)
    xp = (u === nothing || length(u) == 0) ? x : x .- get_mat(kf.B, xlin, u, p, t)*u
    F  = lu(A)
    x̂  = F \ xp
    x̂, _inv_sandwich(F, R + R1), first(logabsdet(F))
end

function _imm_backward_predict(kf::_IMMSmoothableNonlinear, x, R, xlin, u, p, t)
    R1 = get_mat(kf.R1, xlin, u, p, t)
    F  = lu(_dynamics_jacobian(kf, xlin, u, p, t))
    x̂  = xlin + F \ (x - _oop_dynamics(kf)(xlin, u, p, t))
    x̂, _inv_sandwich(F, R + R1), first(logabsdet(F))
end

"""
    ll = _imm_backward_correct!(model, xp, Rp, xf, u, y, p, t)

Correct the backward estimate `model.x, model.R` with the measurement `y`. Nonlinear measurement models are replaced by the affine approximation formed in the forward pass, where `xp, Rp` is the predicted and `xf` the filtered estimate of the forward pass, for the same reason as in `_imm_backward_predict`. Returns the log-likelihood.
"""
_imm_backward_correct!(kf::KalmanFilter, xp, Rp, xf, u, y, p, t) = first(correct!(kf, u, y, p, t))
_imm_backward_correct!(kf, xp, Rp, xf, u, y, p, t) = _imm_backward_correct!(kf, kf.measurement_model, xp, Rp, xf, u, y, p, t)

# Linear measurement models
_imm_backward_correct!(kf, mm::AbstractMeasurementModel, xp, Rp, xf, u, y, p, t) = first(correct!(kf, mm, u, y, p, t))

# The forward pass linearizes at the predicted estimate (EKF) or at the filtered estimate (iterated EKF). Both evaluate the
# covariance matrices at the predicted estimate
_imm_backward_correct!(kf, mm::EKFMeasurementModel, xp, Rp, xf, u, y, p, t) = _imm_linearized_correct!(kf, mm, xp, xp, u, y, p, t)
_imm_backward_correct!(kf, mm::IEKFMeasurementModel, xp, Rp, xf, u, y, p, t) = _imm_linearized_correct!(kf, mm, xf, xp, u, y, p, t)

function _imm_linearized_correct!(kf, mm, xlin, xp, u, y, p, t)
    C   = get_mat(mm.Cjac, xlin, u, p, t)
    R2  = get_mat(mm.R2, xp, u, p, t)
    R12 = mm.R12 === nothing ? nothing : get_mat(mm.R12, xp, u, p, t)
    _imm_affine_correct!(kf, xlin, y .- mm.measurement(xlin, u, p, t), C, R2, R12)
end

# Statistical linearization with the sigma points of the forward pass: y ≈ ŷ + C(x - xp) + v, where C follows from the
# cross-covariance K*S of x and y under the predicted density, and the covariance of v is that of the residuals of the sigma points
function _imm_backward_correct!(kf, mm::UKFMeasurementModel, xp, Rp, xf, u, y, p, t)
    x, R = kf.x, kf.R
    kf.x, kf.R = copy(xp), copy(Rp)
    R2 = get_mat(mm.R2, xp, u, p, t)
    (; e, S, K) = correct!(kf, mm, u, y, p, t; R2)
    kf.x, kf.R = x, R
    C = (cholesky(Symmetric(Rp)) \ (K*S))'
    xs, ys = mm.cache.x0, mm.cache.x1
    ŷ = mean_with_weights(mm.mean, ys, mm.weight_params)
    for i in eachindex(xs, ys)
        ys[i] = ys[i] - C*(xs[i] - xp)
    end
    _imm_affine_correct!(kf, xp, e, C, compute_S(mm, R2, ŷ), nothing)
end

# Measurement update with the affine measurement model y = yh + C(x - xlin) + v, v ∼ N(0, R2), where e = y - yh, and R12 is
# the cross-covariance between the dynamics noise and v, or nothing
function _imm_affine_correct!(kf, xlin, e, C, R2, R12)
    (; x, R) = kf
    e   = e - C*(x - xlin)
    Rxy = R12 === nothing ? R*C' : R*C' + R12
    S   = R12 === nothing ? symmetrize(C*Rxy) + R2 : symmetrize(C*Rxy + R12'C') + R2
    Sᵪ  = cholesky(Symmetric(S))
    K   = Rxy/Sᵪ
    kf.x = x + K*e
    kf.R = symmetrize(R - K*Rxy')
    extended_logpdf(SimpleMvNormal(PDMat(S, Sᵪ)), e)
end

# Computes A⁻¹ M A⁻ᵀ given F = lu(A) and a symmetric matrix M
function _inv_sandwich(F, M)
    AiM = F \ M         # A⁻¹M
    symmetrize(F \ AiM') # A⁻¹(A⁻¹M)ᵀ = A⁻¹MA⁻ᵀ since M is symmetric
end

function _oop_dynamics(kf::Union{ExtendedKalmanFilter{IPD}, UnscentedKalmanFilter{IPD}}) where IPD
    f = kf.dynamics
    if IPD
        return function (x, u, p, t)
            xp = similar(x)
            f(xp, x, u, p, t)
            xp
        end
    else
        return f
    end
end

_dynamics_jacobian(kf::ExtendedKalmanFilter, x, u, p, t) = copy(get_mat(kf.Ajac, x, u, p, t))

function _dynamics_jacobian(kf::UnscentedKalmanFilter, x, u, p, t)
    f = _oop_dynamics(kf)
    ForwardDiff.jacobian(x -> f(x, u, p, t), x)
end
