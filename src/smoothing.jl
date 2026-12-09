
"""
    sol = smooth(filtersol)
    sol = smooth(kf::AbstractKalmanFilter, u::Vector, y::Vector, p=parameters(kf))

Returns a [`KalmanSmoothingSolution`](@ref) with smoothed estimates of state `xT` and covariance `RT` given all input output data `u,y` or an existing filtering solution `filtersol` obtained from [`forward_trajectory`](@ref).

For a Gaussian RTS smoother, request `lag_one=true` to store consecutive-state covariance blocks in `sol.extraT`. With `L = sol.extraT[t]`, the covariance of `x[t+1]-x[t]` is `sol.RT[t+1] + sol.RT[t] - L - L'`. The option uses the same smoother gain and factorization as the marginal update.

The return smoothing can be plotted using `plot(sol)`, see [`KalmanSmoothingSolution`](@ref) and [`KalmanFilteringSolution`](@ref) for details.
"""
function smooth(sol::KalmanFilteringSolution, kf::KalmanFilter, u::AbstractVector=sol.u, y::AbstractVector=sol.y,  p=parameters(kf); lag_one=false)
    (; x,xt,R,Rt,ll) = sol
    T            = length(y)
    xT           = similar(xt)
    RT           = similar(Rt)
    xT[end]      = xt[end]      |> copy
    RT[end]      = Rt[end]      |> copy
    Rlag = lag_one ? similar(RT, T-1) : nothing
    for t = T-1:-1:1
        # A_t propagates step t -> t+1, matching the forward pass which
        # evaluates it at time (t-1)*Ts (so the 3-D array form returns A[:,:,t]).
        C     = Rt[t]*get_mat(kf.A, xt[t], u[t], p, (t-1)*kf.Ts)'/cholesky(Symmetric(R[t+1]))
        lag_one && (Rlag[t] = C * RT[t+1])
        xT[t] = xt[t] .+ C*(xT[t+1] .- x[t+1])
        RT[t] = Rt[t] .+ symmetrize(C*(RT[t+1] .- R[t+1])*C')
    end
    KalmanSmoothingSolution(sol, xT, RT, Rlag)
end

smooth(sol::KalmanFilteringSolution; kwargs...) = smooth(sol, sol.f; kwargs...)

function smooth(kf::KalmanFilter, u::AbstractVector, y::AbstractVector, args...; lag_one=false)
    reset!(kf)
    sol = forward_trajectory(kf, u, y, args...)
    smooth(sol, kf, u, y, args...; lag_one)
end

# This smoother requires more information to be stored from the forward pass, K and S. The benefit of this implementation is that it does not invert the state covariance matrix, instead, it inverts the residual covariance. Pick the smoother that inverts the smallest matrix.
"""
    ssol,ll,λ̃,λ̂,r = smooth_mbf(sol, kf)

Implements the "modified Bryson-Frazier smoother" which is a variant of the Rauch-Tung-Striebel smoother used in [`smooth`](@ref) that does not require the inversion of the state covariance matrix. The smoother is described in "New Kalman filter and smoother consistency tests" by Gibbs.
"""
function smooth_mbf(sol::KalmanFilteringSolution, kf::AbstractKalmanFilter=sol.f, u::AbstractVector=sol.u, y::AbstractVector=sol.y,  p=parameters(kf))
    (; x,xt,R,Rt,ll) = sol
    T            = length(y)
    xT           = similar(xt)
    RT           = similar(Rt)
    xT[end]      = xt[end]      |> copy
    RT[end]      = Rt[end]      |> copy
    λ̃           = similar(xt)
    λ̂           = similar(xt)
    Λ̃           = similar(Rt)
    Λ̂           = similar(Rt) # Λ̂ is the covariance of λ̂
    Λ̂[end] = zero(Rt[end])
    λ̂[end] = zero(xt[end])
    r = similar(λ̂)
    for t = T:-1:1
        # The measurement matrix used at step t is evaluated at the same
        # time as the forward pass uses for the correction at step t.
        if !isassigned(sol.K, t) || sol.K[t] === missing
            # Missing measurement, the recursion is evaluated with zero Kalman gain
            r[t] = λ̂[t]
            λ̃[t] = λ̂[t]
            Λ̃[t] = Λ̂[t]
        else
            ti_H = (t-1)*kf.Ts
            H = get_C(kf, xt[t], u[t], p, ti_H)
            K = sol.K[t]
            S = sol.S[t]
            C = I-K*H

            HTS = H'/S
            r[t] = C'λ̂[t]
            λ̃[t] = -HTS*sol.e[t] + C'λ̂[t] # Wikipedia wrong here, it should be residual instead of measurement
            Λ̃[t] = HTS*H + C'Λ̂[t]*C
        end
        if t > 1
            # The backward propagation λ̂[t-1] = F'*λ̃[t] uses the transition
            # from step t-1 to step t. The forward pass evaluated A there
            # at time (t-2)*Ts (so the 3-D array form returns A[:,:,t-1]).
            F = get_A(kf, xt[t-1], u[t-1], p, (t-2)*kf.Ts)
            λ̂[t-1] = F'*λ̃[t]
            Λ̂[t-1] = F'Λ̃[t]*F
        end
        
        xT[t] = xt[t] .- Rt[t]*λ̂[t]
        RT[t] = Rt[t] .- symmetrize(Rt[t]*Λ̂[t]*Rt[t])
        # if true
        #     # Project onto closest positive definite matrix
        #     eiv = eigen(RT[t])
        #     RT[t] = symmetrize(eiv.vectors * Diagonal(max.(eiv.values, 1e-3)) * eiv.vectors')
        # end

        # The alternative formulation below is bad when there are missing values in the measurement sequence
        # xT[t] = x[t] .- R[t]*λ̃[t]
        # RT[t] = R[t] .- symmetrize(R[t]*Λ̃[t]*R[t])
    end
    KalmanSmoothingSolution(sol, xT, RT),ll,λ̃,λ̂,r
end

get_A(kf::KalmanFilter, x, u, p, t) = get_mat(kf.A, x, u, p, t)
get_C(kf::KalmanFilter, x, u, p, t) = get_mat(kf.C, x, u, p, t)

abstract type ParticleSmoothingMethod end

"""
    FFBSi(; transition_logpdf = nothing)

Particle smoothing by forward filtering, backward simulation (FFBSi) [Godsill, Doucet and West (2004)], for use with [`smooth`](@ref). Each of the `M` smoothing trajectories is drawn backwards in time, the particle at time step ``t`` is drawn among the filter particles ``x_t^i`` with probability proportional to ``w_t^i \\, p(x_{t+1} \\mid x_t^i)``. The computational cost is ``O(MNT)``.

The method requires the transition density ``p(x_{t+1} \\mid x_t)``:
- By default, the noise in the dynamics is assumed to be additive with density `dynamics_density(pf)`, i.e., ``\\log p(x_{t+1} \\mid x_t) = \\log p_w(x_{t+1} - f(x_t, u_t, p, t))``. For an [`AdvancedParticleFilter`](@ref), this is correct only if the dynamics function adds noise with the density `dynamics_density` to the noise-free prediction `dynamics(x, u, p, t, false)`.
- `transition_logpdf(x⁺, x, u, p, t) -> log p(x⁺ | x)`: A function that evaluates the log-density of the transition from `x` to `x⁺` under the input `u`. Use this when the noise is not additive but the transition density is known, e.g., for state-dependent noise.

If the transition density is not available, use [`ParticleGibbsSmoother`](@ref) or [`GenealogySmoother`](@ref).
"""
@kwdef struct FFBSi{F} <: ParticleSmoothingMethod
    transition_logpdf::F = nothing
end

"""
    GenealogySmoother(; lag = nothing)

Particle smoothing by tracing the ancestry of the particles of the forward filter [Kitagawa (1996)], for use with [`smooth`](@ref). This method requires only the ancestor indices recorded by [`forward_trajectory`](@ref). It does not require the transition density, and the computational cost in addition to the forward filter is ``O(MT)`` without a lag and ``O(MTL)`` with lag ``L``.

- `lag = nothing`: The `M` returned trajectories are ancestral paths of particles drawn according to the weights at the final time step. They are samples from the particle approximation of the joint smoothing distribution ``p(x_{1:T} \\mid y_{1:T})``. Due to resampling, the number of distinct ancestors decreases rapidly backwards in time (path degeneracy), and the approximation of the smoothing distribution is poor for time steps far from the end of the data set.
- `lag = L::Int`: Fixed-lag smoothing [Kitagawa and Sato (2001); Olsson, Cappé, Douc and Moulines (2008)]. The smoothing distribution at time step ``t`` is approximated by ``p(x_t \\mid y_{1:\\min(t+L, T)})``, i.e., by the ancestors at time step ``t`` of particles drawn at time step ``t+L``. The lag determines the trade-off between the bias (small `L`) and the variance caused by path degeneracy (large `L`). `lag = 0` gives the filtering distribution. With a lag, the samples at different time steps are drawn independently, the rows of the returned matrix are thus samples of the marginal smoothing distributions rather than trajectories.
"""
@kwdef struct GenealogySmoother{L} <: ParticleSmoothingMethod
    lag::L = nothing
end

"""
    ParticleGibbsSmoother(; burnin = 10, thin = 1)

Particle smoothing by the particle Gibbs sampler, i.e., by iterated conditional particle filters [Andrieu, Doucet and Holenstein (2010)], for use with [`smooth`](@ref). The method does not require the transition density, it only requires the operations performed by the particle filter itself, i.e., sampling of the dynamics and evaluation of the measurement likelihood. This makes it suitable for an [`AdvancedParticleFilter`](@ref) with non-additive noise or discrete state variables.

Each iteration runs a conditional particle filter, in which one particle is constrained to follow a reference trajectory, and draws a new reference trajectory by tracing the ancestry of a particle drawn according to the weights at the final time step. This defines a Markov chain that has the joint smoothing distribution ``p(x_{1:T} \\mid y_{1:T})`` as its stationary distribution, for any number of particles `N`. The initial reference trajectory is an ancestral path of the unconditional forward filter. For an [`AuxiliaryParticleFilter`](@ref), the conditional auxiliary particle filter [Pitt, Silva, Giordani and Kohn (2012)] is used. The conditional resampling is multinomial, irrespective of the resampling strategy of the filter, while the decision whether or not to resample follows the filter's `resample_threshold`.

- `burnin`: The number of initial iterations that are discarded.
- `thin`: Every `thin`-th iteration after the burn-in is kept, `smooth` thus runs `burnin + M*thin` conditional particle filters, each with the computational cost of the forward filter.

Due to path degeneracy, the reference trajectory is retained with high probability for time steps far from the end of the data set, consecutive trajectories are therefore correlated there. The correlation decreases with the number of particles `N`; a number of particles proportional to the length of the data set ensures a mixing rate that does not deteriorate with the length of the data set [Lindsten, Douc and Moulines (2015)]. The mixing may be assessed by the fraction of iterations in which the trajectory changes at time step `t`, `mean(xb[m,t] != xb[m-1,t] for m in 2:M)` (with `thin = 1`); a fraction close to zero indicates that the chain has not explored the smoothing distribution at this time step. For an [`AuxiliaryParticleFilter`](@ref), first-stage weights that are much sharper than the predictive density ``p(y_{t+1} \\mid x_t)`` give the reference particle a large second-stage weight, and the chain may then retain the reference trajectory in nearly all iterations; see [`AuxiliaryParticleFilter`](@ref) for the choice of first-stage weights.

Supported filters are [`ParticleFilter`](@ref), [`AdvancedParticleFilter`](@ref), and [`AuxiliaryParticleFilter`](@ref) of these.
"""
@kwdef struct ParticleGibbsSmoother <: ParticleSmoothingMethod
    burnin::Int = 10
    thin::Int = 1
end

"""
    xb,ll = smooth(pf, M, u, y, p=parameters(pf); method = FFBSi())
    xb,ll = smooth(sol::ParticleFilteringSolution, M, p=parameters(sol.f); method = FFBSi())
    xb,ll = smooth(pf, xf, wf, wef, ll, M, u, y, p=parameters(pf))

Perform particle smoothing and return `M` smoothed particles per time step in a matrix `xb` of size `(M, T)`, together with the log-likelihood `ll` estimated by the forward filter. The second form uses the solution `sol` of [`forward_trajectory`](@ref) rather than running the filter. The third form performs FFBSi with the default transition density.

The smoothing method is selected by `method`:
- [`FFBSi`](@ref): Forward filtering, backward simulation. Requires the transition density, which by default is formed from the additive noise density `dynamics_density(pf)`.
- [`ParticleGibbsSmoother`](@ref): Iterated conditional particle filters. Does not require the transition density, suitable for an [`AdvancedParticleFilter`](@ref) with non-additive noise.
- [`GenealogySmoother`](@ref): Ancestral paths of the forward filter, optionally with a fixed lag. Does not require the transition density and has the lowest computational cost, but suffers from path degeneracy.

See also [`smoothed_trajs`](@ref), [`smoothed_mean`](@ref), [`smoothed_cov`](@ref)
"""
function smooth(pf::AbstractParticleFilter, M, u, y, p=parameters(pf); method::ParticleSmoothingMethod = FFBSi())
    sol = forward_trajectory(pf, u, y, p)
    smooth(sol, M, p; method)
end

smooth(sol::ParticleFilteringSolution, M::Integer, p=parameters(sol.f); method::ParticleSmoothingMethod = FFBSi()) = _smooth(method, sol, M, p)

function smooth(pf::AbstractParticleFilter, xf, wf, wef, ll, M, u, y, p=parameters(pf))
    ffbsi(pf, transition_logpdf_function(pf, nothing), xf, wf, wef, M, u, p), ll
end

_smooth(method::FFBSi, sol, M, p) = ffbsi(sol.f, transition_logpdf_function(sol.f, method.transition_logpdf), sol.x, sol.w, sol.we, M, sol.u, p), sol.ll

function transition_logpdf_function(pf, ::Nothing)
    df = dynamics_density(pf)
    df === nothing && throw(ArgumentError("FFBSi requires the transition density, but the dynamics density of the filter is `nothing`. Provide the transition density as `FFBSi(; transition_logpdf)`, or use a smoothing method that does not require the transition density, `ParticleGibbsSmoother()` or `GenealogySmoother()`."))
    f = dynamics(pf)
    (x⁺, x, u, p, t) -> extended_logpdf(df, x⁺, f(x, u, p, t), t)
end
transition_logpdf_function(pf, transition_logpdf) = transition_logpdf

function ffbsi(pf, transition_logpdf::F, xf, wf, wef, M, u, p) where F
    T = size(xf, 2)
    N = num_particles(pf)
    @assert M <= N "Must extend cache size of bins and j to allow this"
    xb = Array{particletype(pf)}(undef,M,T)
    j = resample(rng(pf), resampling_strategy(pf), wef[:,T], M)
    for i = 1:M
        xb[i,T] = xf[j[i], T]
    end
    wb = Vector{Float64}(undef,N)
    @inbounds for t = T-1:-1:1
        ti = (t-1)*pf.Ts
        for m = 1:M
            for n = 1:N
                wb[n] = wf[n,t] + transition_logpdf(xb[m,t+1], xf[n,t], u[t], p, ti)
            end
            i = draw_one_categorical(pf,wb)
            xb[m,t] = xf[i, t]
        end
    end
    return xb
end

function _smooth(method::GenealogySmoother, sol, M, p)
    sol.a === nothing && throw(ArgumentError("The solution does not contain the ancestor indices required by the GenealogySmoother."))
    genealogy_paths(sol.f, sol.x, sol.a, sol.we, M, method.lag), sol.ll
end

"Store the particles along the ancestry of particle `k` at time step `s` in `xb[m, t:s]`"
function trace_ancestors!(xb, m, x, a, k, s, t)
    @inbounds for τ = s:-1:t
        xb[m,τ] = x[k,τ]
        k = a[k,τ]
    end
    xb
end

function genealogy_paths(pf, x, a, we, M, lag)
    T = size(x, 2)
    xb = similar(x, M, T)
    if lag === nothing
        k = resample(rng(pf), resampling_strategy(pf), we[:,T], M)
        for m = 1:M
            trace_ancestors!(xb, m, x, a, k[m], T, 1)
        end
    else
        lag >= 0 || throw(ArgumentError("The lag must be non-negative, got lag = $lag"))
        for t = 1:T
            s = min(t + lag, T)
            k = resample(rng(pf), resampling_strategy(pf), we[:,s], M)
            @inbounds for m = 1:M
                km = k[m]
                for τ = s:-1:t+1
                    km = a[km,τ]
                end
                xb[m,t] = x[km,t]
            end
        end
    end
    xb
end

supports_conditional_smc(pf) = false
supports_conditional_smc(::Union{ParticleFilter, AdvancedParticleFilter}) = true
supports_conditional_smc(pf::AuxiliaryParticleFilter) = supports_conditional_smc(pf.pf)

function _smooth(method::ParticleGibbsSmoother, sol, M, p)
    pf = sol.f
    supports_conditional_smc(pf) || throw(ArgumentError("The ParticleGibbsSmoother does not support filters of type $(nameof(typeof(pf))), supported filters are ParticleFilter, AdvancedParticleFilter and AuxiliaryParticleFilter of these."))
    sol.a === nothing && throw(ArgumentError("The solution does not contain the ancestor indices required by the ParticleGibbsSmoother."))
    (; burnin, thin) = method
    burnin >= 0 && thin >= 1 || throw(ArgumentError("burnin must be non-negative and thin must be positive, got burnin = $burnin and thin = $thin"))
    (; u, y) = sol
    N, T = size(sol.x)
    xref = genealogy_paths(pf, sol.x, sol.a, sol.we, 1, nothing) # 1×T matrix holding the reference trajectory
    xb = Array{particletype(pf)}(undef, M, T)
    x  = Array{particletype(pf)}(undef, N, T)
    we = Array{Float64}(undef, N, T)
    a  = Matrix{Int}(undef, N, T)
    a[:,1] .= 1:N
    m = 0
    for iter = 1:burnin + M*thin
        conditional_forward_trajectory!(x, we, a, pf, u, y, p, xref)
        k = draw_categorical(rng(pf), @view(we[:,T]))
        trace_ancestors!(xref, 1, x, a, k, T, 1)
        if iter > burnin && (iter - burnin) % thin == 0
            m += 1
            xb[m, :] .= @view xref[1, :]
        end
    end
    xb, sol.ll
end

"Draw an index from the categorical distribution with (possibly unnormalized) weights `we`"
function draw_categorical(rng, we)
    r = sum(we)*rand(rng)
    c = zero(eltype(we))
    @inbounds for i in eachindex(we)
        c += we[i]
        r <= c && return i
    end
    lastindex(we)
end

"""
    conditional_forward_trajectory!(x, we, a, pf, u, y, p, xref)

Run a conditional particle filter, in which particle `N` follows the reference trajectory `xref`, and store the particles, the normalized weights and the ancestor indices in `x, we, a`.
"""
function conditional_forward_trajectory!(x, we, a, pf, u, y, p, xref)
    reset!(pf)
    s = state(pf)
    N = num_particles(pf)
    T = length(y)
    s.x[N] = s.xprev[N] = xref[1]
    for t = 1:T
        ti = (t-1)*pf.Ts
        correct!(pf, u[t], y[t], p, ti)
        x[:,t] .= particles(pf)
        we[:,t] .= expweights(pf)
        t == T && break
        conditional_predict!(pf, u, y, p, t, ti, xref[t+1])
        a[:,t+1] .= s.j
    end
    x
end

conditional_predict!(pf, u, y, p, t, ti, xref) = _predict!(pf, u[t], p, ti, xref)
conditional_predict!(pf::AuxiliaryParticleFilter, u, y, p, t, ti, xref) = _predict!(pf, u[t], y[t+1], p, ti, xref)

"""
    sse(f::AbstractFilter, u, y, p = parameters(pf), λ = 1; post_update_cb=(f, u, y, p, ll, e)->nothing)

Calculate the sum of squared one-step prediction errors ``\\sum dot(e, λ, e)``.
- `f`: Any Kalman-type filter, i.e., a subtype of `AbstractKalmanFilter`. Particle filters and [`IMM`](@ref) are not supported since they do not return prediction errors, use [`loglik`](@ref) for these.
- `λ`: May be a weighting matrix. A commonly used metric is `λ = Diagonal(1 ./ (mag.^2))`, where `mag` is a vector of the "typical magnitude" of each output.

Missing measurements (see [`LowLevelParticleFilters.ismissing_measurement`](@ref)) do not contribute to the sum.

See also [`LowLevelParticleFilters.prediction_errors!`](@ref) which returns the prediction errors themselves rather than their sum of squares (for use with Gauss-Newton style optimization), and [`LowLevelParticleFilters.multistep_sse`](@ref) for multi-step prediction errors.
"""
function sse(f::AbstractFilter, u, y, p=parameters(f), λ=1; post_update_cb=(args...)->nothing)
    check_prediction_error_support(f, "sse")
    check_quantization_support(f, "sse")
    reset!(f)
    sum(zip(u, y)) do (u,y)
        ll, e = f(u,y,p)
        post_update_cb(f, u, y, p, ll, e)
        e === missing ? zero(ll) : dot(e, λ, e)
    end
end

check_prediction_error_support(f::AbstractKalmanFilter, fname) = nothing
check_prediction_error_support(f, fname) = throw(ArgumentError("$fname requires a Kalman-type filter (a subtype of AbstractKalmanFilter) that returns one-step prediction errors, got a filter of type $(nameof(typeof(f))). Use loglik for particle filters and IMM."))

negative_radicand_error(c, offset) = error("Negative value ($c) inside square root when calculating log-likelihood residuals. Increase the offset argument of prediction_errors! or loglik_residuals! (currently offset=$offset)")

"""
    loglik_residuals!(res, ret, offset=0)

Write the log-likelihood residuals of one correction into `res`, where `ret` is the result of
[`correct!`](@ref) (or of calling the filter) for a measurement with `ny` outputs, and `res` is a
vector of length `ny+1`. The residuals satisfy `sum(abs2, res) ≈ -ret.ll + offset`, which makes it
possible to assemble the residual vector of a Gauss-Newton maximum-likelihood problem from
individual corrections, for example when several measurements are processed at the same time
instant. [`LowLevelParticleFilters.prediction_errors!`](@ref) with `loglik = true` uses this
function for each time step.

- For a Gaussian correction, the first `ny` entries are the innovation whitened by the lower
  Cholesky factor of the innovation covariance and divided by ``\\sqrt{2}``, and the last entry is
  ``\\sqrt{\\frac{1}{2}(\\log\\det S + n_y \\log 2π) + \\text{offset}}``.
- For a correction with a [`QuantizedMeasurementModel`](@ref), the residuals are those described
  in [`LowLevelParticleFilters.prediction_errors!`](@ref).
- For a correction with a [`CompositeMeasurementModel`](@ref), the first `ny` entries are the
  concatenated residuals of the component models, and the last entry is the square root of the sum
  of their constant terms plus `offset`. The component models may be Gaussian or quantized.
- For a missing measurement, the first entries are zero and the last entry is `sqrt(offset)`.
  The returned `ret` does not contain the number of outputs, and the length of `res` is therefore
  not validated in this case; the caller must provide a vector of length `ny+1`.

The `offset` is to be chosen large enough for the expression inside the square root to be
nonnegative over the parameter domain explored during estimation, and to be held fixed during the
optimization. An error is thrown if the expression is negative.
"""
function loglik_residuals!(res, ret, offset=0)
    e = ret[2]
    if e === missing
        isempty(res) && throw(DimensionMismatch("The residual vector must have length ny+1, got an empty vector"))
        offset < 0 && negative_radicand_error(offset, offset)
        fill!(res, 0)
        res[end] = sqrt(offset)
        return res
    end
    ny = length(e)
    length(res) == ny + 1 || throw(DimensionMismatch("The residual vector must have length ny+1 = $(ny+1), got $(length(res))"))
    c = loglik_terms!(view(res, 1:ny), ret) + offset
    c < 0 && negative_radicand_error(c, offset)
    res[end] = sqrt_residual(c)
    res
end

"""
    sqrt_residual(x)

Square root of a nonnegative residual term `x`, with value and derivative zero at `x = 0`. The
derivative of `sqrt` is unbounded at zero and evaluates to `NaN` for a dual number with zero partials,
which occurs, e.g., for the constant term of a correction with only quantized outputs and `offset = 0`.
"""
sqrt_residual(x) = x > 0 ? sqrt(x) : zero(sqrt(one(x)))

# Results of correct! with a CompositeMeasurementModel and a QuantizedMeasurementModel
const CompositeCorrection = NamedTuple{(:ll, :e, :S, :Sᵪ, :K, :parts)}
const QuantizedCorrection = NamedTuple{(:ll, :e, :S, :Sᵪ, :K, :lls, :r, :quantized)}

"""
    c = loglik_terms!(r, ret)

Write the log-likelihood residuals of the `ny` outputs of the correction result `ret` into `r` and
return the remaining constant term `c`, such that `sum(abs2, r) + c == -ret.ll`.
"""
function loglik_terms!(r, ret)
    _, e, _, Sᵪ = ret
    ldiv!(r, Sᵪ.L, e) # r'r = e'S⁻¹e since S = LL'
    r ./= sqrt(2*one(eltype(r)))
    (logdet(Sᵪ) + length(e)*log(2*one(eltype(r))*π))/2
end

# The component corrections are sequential, the likelihood is the product of their likelihoods
function loglik_terms!(r, ret::CompositeCorrection)
    c = zero(eltype(r))
    i = 0
    for part in ret.parts
        n = length(part.e)
        c += loglik_terms!(view(r, i+1:i+n), part)
        i += n
    end
    c
end

loglik_terms!(r, ret::QuantizedCorrection) = quantized_loglik_terms!(r, ret)

"""
    prediction_errors!(res, f::AbstractFilter, u, y, p = parameters(f), λ = 1; loglik = false)

Calculate the prediction errors and store the result in `res`. Similar to [`sse`](@ref), this function is useful for sum-of-squares optimization. In contrast to `sse`, this function returns the residuals themselves rather than their sum of squares. This is useful for Gauss-Newton style optimizers, such as [LeastSquaresOptim.LevenbergMarquardt](https://github.com/matthieugomez/LeastSquaresOptim.jl).

# Arguments:
- `res`: A vector of length `ny*length(y)`. Note, for each datapoint in `u` and `u`, there are `ny` outputs, and thus `ny` residuals. If `loglik = true`, the length of `res` must be `length(y)*(ny+1)`, since an extra residual is added for the log-determinant term.
- `f`: Any Kalman type filter
- `λ`: A weighting factor to minimize `dot(e, λ, e)`. A commonly used metric is `λ = Diagonal(1 ./ (mag.^2))`, where `mag` is a vector of the "typical magnitude" of each output. Internally, the square root of `W = sqrt(λ)` is calculated so that the residuals stored in `res` are `W*e`.
- `loglik`: If `true`, the residuals are calculated as `(Sᵪ.L\e)/√2`, where `Sᵪ` is the Cholesky factor of the innovation covariance. This turns least-squares optimization into maximum likelihood estimation. When this is true, the `λ` argument is ignored and the length of `res` must be `length(y)*(ny+1)`, where an extra residual per time step is added for the log-determinant term.
- `offset`: When using `loglik = true`, an offset may be added to the log-determinant term to avoid negative values inside the square root. The result of adding this offset is that the log-likelihood is shifted by a constant value, which does not affect optimization. With `loglik = true`, the residuals satisfy `res'res == -ll + length(y)*offset`, where `ll` is the log-likelihood.

For a filter with a [`QuantizedMeasurementModel`](@ref), only `loglik = true` is supported; the residual of a quantized output is then ``\\sqrt{-\\log P_i}``, where ``P_i`` is the predicted probability of the band of the measurement, and the identity `res'res == -ll + length(y)*offset` holds as well.

For missing measurements (see [`LowLevelParticleFilters.ismissing_measurement`](@ref)), the `ny` residuals of the time step are zero, and the additional residual of the log-determinant term (when `loglik = true`) equals `sqrt(offset)`. The layout of `res` is thus independent of which measurements are missing.

With `loglik = true`, the residuals of each time step are computed by [`loglik_residuals!`](@ref), which may be used directly to assemble residual vectors from individual corrections.

See example in [Solving using Gauss-Newton optimization](@ref). See also [`LowLevelParticleFilters.multistep_prediction_errors!`](@ref) for multi-step prediction errors.
"""
function prediction_errors!(res, f::AbstractFilter, u, y, p=parameters(f), λ=1; loglik=false, offset=0)
    check_prediction_error_support(f, "prediction_errors!")
    loglik || check_quantization_support(f, "prediction_errors! with loglik = false")
    reset!(f)
    ny = f.ny
    N = length(u)
    length(y) == N || throw(DimensionMismatch("u and y must have the same length, got $N and $(length(y))"))
    if loglik
        # Need one extra residual per time step for the constant term
        length(res) == N*(ny + 1) || error("When loglik=true, residual vector length must be N*(ny+1)")
    else
        length(res) == N*ny ||
        error("Residual vector length must be N*ny")
        W = sqrt(λ)  # only used in non-loglik branch
    end
    # index ranges
    idx = 0
    for (uk, yk) in zip(u, y)
        ret = f(uk, yk, p)
        e = ret[2]
        # Place for the ny residuals for this timestep
        inds = (idx+1):(idx+ny)

        if loglik
            loglik_residuals!(view(res, idx+1:idx+ny+1), ret, offset)
            idx += ny + 1
        elseif e === missing
            @views res[inds] .= 0
            idx += ny
        else
            # plain weighted prediction errors for LS fitting
            # r'r = λ * e'e
            @views mul!(res[inds], W, e)
            idx += ny
        end
    end
    return res
end

"""
    ll = loglik(filter, u, y, p=parameters(filter))

Calculate log-likelihood for entire sequences `u,y`.


See also [`loglik_x`](@ref) for Kalman-type filters when an accurate state sequence `x` is available.
"""
function loglik(f::AbstractFilter,u,y,p=parameters(f); kwargs...)
    reset!(f)
    sum(x->f(x[1],x[2],p; kwargs...)[1], zip(u, y))
end

function loglik(pf::AuxiliaryParticleFilter,u,y,p=parameters(pf))
    reset!(pf)
    ll = sum(t->pf(u[t],y[t],y[t+1],p,(t-1)*pf.Ts)[1], 1:length(u)-1)
    ll + pf.pf(u[end],y[end], p, (length(u)-1)*pf.Ts)[1]
end

"""
    ll = loglik_x(kf, u, y, x, p=parameters(kf))

For Kalman-type filters when an accurate state sequence `x` is available, such as when data is obtained from a simulation or in a lab setting, the log-likelihood can be calculated using the state prediction errors rather than the output prediction errors. In this case, `logpdf(f.R, x-x̂)` is used rather than `logpdf(S, y-ŷ)`.
"""
function loglik_x(f::AbstractKalmanFilter,u,y,x::AbstractVector,p=parameters(f); kwargs...)
    length(u) == length(y) == length(x) || throw(ArgumentError("u, y, and x must have the same length"))
    reset!(f)
    sum(1:length(u)-1) do i
        ui,yi,xi = u[i],y[i],x[i]
        xh = f.x
        xe = xi .- xh
        # The paper https://liu.diva-portal.org/smash/get/diva2:1641373/FULLTEXT01.pdf suggests performing the correct step before calculating the logpdf, but the example https://baggepinnen.github.io/LowLevelParticleFilters.jl/stable/parameter_estimation/#Maximum-likelihood-estimation where the data is simulated with dynamics_noise=false
        # xs,u,y = simulate(pf,300,df, dynamics_noise=false)
        # suggests that one shall use the prediction errors rather than the filtering errors. With prediciton errors, ll increases as s gets smaller and decreases as s gets bigger. With filtering errors, ll plateaus for large s which is not what we want
        yi === missing || ismissing_measurement(yi) || correct!(f,ui,yi,p; kwargs...)
        predict!(f,ui,p; kwargs...)
        ll = extended_logpdf(SimpleMvNormal(f.R), xe)
        ll
    end
end

"""
    ll(θ) = log_likelihood_fun(filter_from_parameters, priors::Vector{Distribution}, u, y, p)
    ll(θ) = log_likelihood_fun(filter_from_parameters, priors::Vector{Distribution}, u, y, x, p)

Return the function `θ -> log p(y|θ) + log p(θ)`, where the filter is constructed by `filter_from_parameters`.

The constructor is called as `filter_from_parameters(θ)` the first time, and as `filter_from_parameters(θ, previous_filter)` afterwards if such a method exists, which permits reusing the memory of the previous filter (e.g., the particles of a particle filter). An exception thrown when constructing the filter or computing the log-likelihood results in `-Inf`, except for `MethodError`, `UndefVarError` and `InterruptException`, which are rethrown.

The returned function stores the previous filter and is therefore not safe to call from several threads at the same time; [`metropolis_threaded`](@ref) gives each chain its own copy.
"""
function log_likelihood_fun(filter_from_parameters,priors::AbstractVector,args...)
    pf = nothing
    function (θ)
        length(θ) == length(priors) || throw(ArgumentError("Input must have same length as priors"))
        ll = sum(i->extended_logpdf(priors[i], θ[i]), eachindex(priors))
        isfinite(ll) || return eltype(θ)(-Inf)
        try
            pf = (pf === nothing || !applicable(filter_from_parameters, θ, pf)) ?
                filter_from_parameters(θ) : filter_from_parameters(θ, pf)
            return ll + loglik(pf,args...)
        catch err
            err isa Union{MethodError, UndefVarError, InterruptException} && rethrow()
            return eltype(θ)(-Inf)
        end
    end
end

function naive_sampler(θ₀)
    any(iszero,θ₀) && throw(ArgumentError("Naive sampler does not work if initial parameter vector contains zeros (it was going to return θ -> θ .+ rand(MvNormal(0.1abs.(θ₀))), but that is not a good idea if θ₀ is zero."))
    θ -> θ .+ rand(SimpleMvNormal(0*θ₀, Diagonal(0.1abs.(θ₀))))
end

"""
    metropolis(ll::Function(θ), R::Int, θ₀::Vector, draw::Function(θ) = naive_sampler(θ₀))

Performs MCMC sampling using the marginal Metropolis (-Hastings) algorithm
`draw = θ -> θ'` samples a new parameter vector given an old parameter vector. The distribution must be symmetric, e.g., a Gaussian. `R` is the number of iterations.
See `log_likelihood_fun`

# Example:
```julia
filter_from_parameters(θ) = ParticleFilter(N, dynamics, measurement, MvNormal(n,exp(θ[1])), MvNormal(p,exp(θ[2])), d0)
priors = [Normal(0,0.1),Normal(0,0.1)]
ll     = log_likelihood_fun(filter_from_parameters,priors,u,y,1)
θ₀ = log.([1.,1.]) # Initial point
draw = θ -> θ .+ rand(MvNormal(0.1ones(2))) # Function that proposes new parameters (has to be symmetric)
burnin = 200 # If using threaded call, provide number of burnin iterations
# @time theta, lls = metropolis(ll, 2000, θ₀, draw) # Run single threaded
# thetam = reduce(hcat, theta)'
@time thetalls = LowLevelParticleFilters.metropolis_threaded(burnin, ll, 5000, θ₀, draw) # run on all threads, will provide (2000-burnin)*nthreads() samples
histogram(exp.(thetalls[:,1:2]), layout=3)
plot!(thetalls[:,3], subplot=3) # if threaded call, log likelihoods are in the last column
```
"""
function metropolis(ll, R, θ₀, draw = naive_sampler(θ₀))
    params    = Vector{typeof(θ₀)}(undef,R)
    lls       = Vector{Float64}(undef,R)
    params[1] = θ₀
    lls[1]    = ll(θ₀)
    for i = 2:R
        θ = draw(params[i-1])
        lli = ll(θ)
        if rand() < exp(lli-lls[i-1])
            params[i] = θ
            lls[i] = lli
        else
            params[i] = params[i-1]
            lls[i] = lls[i-1]
        end
    end
    params, lls
end

"""
    metropolis_threaded(burnin, args...; nthreads=Threads.nthreads())

Run `nthreads` individual Markov chains. `args...` are the same as for [`metropolis`](@ref). Each chain uses its own `deepcopy` of the log-likelihood function `ll = args[1]`, so that a function that stores state, such as the one returned by [`log_likelihood_fun`](@ref), is not shared between threads.
"""
function metropolis_threaded(burnin, args...; nthreads=Threads.nthreads())
    res = []
    mtx = ReentrantLock()
    Threads.@threads for i = 1:nthreads
        p,l = metropolis(deepcopy(args[1]), Base.tail(args)...)
        resi = [reduce(hcat,p)' l]
        resi = resi[burnin+1:end,:]
        lock(mtx)
        push!(res, resi)
        unlock(mtx)
    end
    reduce(vcat,res)
end



"""
    smoothed_mean(xb)

Helper function to calculate the mean of smoothed particle trajectories
"""
function smoothed_mean(xb)
    M,T = size(xb)
    n = length(xb[1])
    xbm = vec(mean(xb,dims=1))
    reduce(hcat, xbm)
end

"""
    smoothed_cov(xb)

Helper function to calculate the covariance of smoothed particle trajectories
"""
function smoothed_cov(xb)
    M,T = size(xb)
    n = length(xb[1])
    xbc = [cov(copy(reshape(reinterpret(Float64, xb[:,t]),n,M)),dims=2) for t = 1:T]
end

"""
    smoothed_trajs(xb)

Helper function to get particle trajectories as a 3-dimensions array (N,M,T) instead of matrix of vectors.
"""
function smoothed_trajs(xb)
    M,T = size(xb)
    n = length(xb[1])
    copy(reshape(reinterpret(Float64, xb), n,M,T))
end
