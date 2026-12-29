# Interacting multiple models

mutable struct IMM{MT, PT, XT, RT, μT, PAT, NX, NR, PM} <: AbstractFilter
    models::MT
    P::PT
    x::XT
    R::RT
    μ::μT
    μ0::μT
    p::PAT
    new_x::NX
    new_R::NR
    interact::Bool
    names::SignalNames
    Pt::PM            # The transition matrix of the most recent prediction, used only if P is not a matrix
    Pt_evaluated::Bool # Whether Pt has been evaluated since the last reset
end


"""
    IMM(models, P, μ; check = true, p = NullParameters(), interact = true, names)

Interacting Multiple Model (IMM) filter. This filter is a combination of multiple Kalman-type filters, each with its own state and covariance. The IMM filter is a probabilistically weighted average of the states and covariances of the individual filters. The weights are determined by the probability matrix `P` and the mixing probabilities `μ`.

This implmentation allows for any combination of Kalman-type estimators to be used in the internal ensemble of models, and is not limited to linear estimators. This class of models encompasses others, such as 
- Jump Markov Linear Systems (JMLS)
- Multiple-model filters (interactivity can be turned off by setting `interact=false`)
- Multiple Hypothesis Tracking (MHT)

!!! warning "Experimental"
    This filter is currently considered experimental and the user interface may change in the future without respecting semantic versioning.

In addition to the [`predict!`](@ref) and [`correct!`](@ref) steps, the IMM filter has an [`interact!`](@ref) method that updates the states and covariances of the individual filters based on the mixing probabilities. The [`combine!`](@ref) method combines the states and covariances of the individual filters into a single state and covariance. These four functions are typically called in either of the orders
- `correct!, combine!, interact!, predict!` (as is done in [`update!`](@ref))
- `interact!, predict!, correct!, combine!` (as is done in the reference cited below)

These two orders are cyclic permutations of each other, and the order used in [`update!`](@ref) is chosen to align with the order used in the other filters, where the initial condition is corrected using the first measurement, i.e., we assume the first measurement updates ``x(0|-1)`` to ``x(0|0)``.

The initial (combined) state and covariance of the IMM filter is made up of the weighted average of the states and covariances of the individual filters. The weights are the initial mixing probabilities `μ`.

Fixed-interval smoothing of the state and the mode probabilities is available through [`smooth`](@ref), which implements the two-filter IMM smoother of Helmick, Blair and Hoffman (1995).

Ref: "Interacting multiple model methods in target tracking: a survey", E. Mazor; A. Averbuch; Y. Bar-Shalom; J. Dayan

# Arguments:
- `models`: An array of Kalman-type filters, such as [`KalmanFilter`](@ref), [`ExtendedKalmanFilter`](@ref), [`UnscentedKalmanFilter`](@ref), etc. The state of each model must have the same meaning, such that forming a weighted average makes sense.
- `P`: The mode-transition probability matrix. `P[i,j]` is the probability of transitioning from mode `i` to mode `j` (each row must sum to one). `P` may also be a function `P(x, u, p, t)` that returns this matrix, or a three-dimensional array with time along the last dimension (requires `Ts = 1`), see the section below.
- `μ`: The initial mixing probabilities. `μ[i]` is the probability of being in mode `i` at the initial contidion (must sum to one).
- `check`: If `true`, check that the inputs are valid. If `false`, skip the checks.
- `p`: Parameters for the filter. NOTE: this `p` is shared among all internal filters. The internal `p` of each filter will be overridden by this one.
- `interact`: If `true`, the filter will run the interaction as part of [`update!`](@ref) and [`forward_trajectory`](@ref). If `false`, the filter will not run the interaction step. This choice can be overridden by passing the keyword argument `interact` to the respective functions.
- `names`: A [`SignalNames`](@ref) object that specifies the names of the state, input and output signals, used as labels when plotting filtering and smoothing solutions. Defaults to the names of the first model with the system name `"IMM"`.

# Transition probabilities that depend on state, input, parameters or time
If `P` is a function, `P(x, u, p, t)` contains the probabilities of the mode transitions from time `t` to `t + Ts`, where `x` is the combined state estimate `imm.x`, and `u` and `p` are the input and the parameters at time `t`. The function is evaluated by [`interact!`](@ref) and [`predict!`](@ref), and the matrix evaluated by `predict!` is also used in the following [`correct!`](@ref), which refers to the same transition. If `correct!` is called before the first prediction, as is done by [`update!`](@ref) and [`forward_trajectory`](@ref), `P` is evaluated for the arguments of `correct!` and the initial state estimate. The function must return the same matrix if it is called repeatedly with the same arguments.

The size of the returned matrix is verified, but not that its rows sum to one.
"""
function IMM(models, P, μ::AbstractVector; check=true, p = NullParameters(), interact = true, names = SignalNames(models[1].names, "IMM"))
    N = length(models)
    if check
        length(μ) == N || throw(ArgumentError("μ must have the same length as the number of models"))
        sum(μ) ≈ 1.0 || throw(ArgumentError("μ must sum to 1.0"))
        if P isa AbstractMatrix
            LinearAlgebra.checksquare(P) == N || throw(ArgumentError("P must be square with side length same as the number of models"))
            all(x ≈ 1 for x in sum(P, dims=2)) || throw(ArgumentError("P must sum to 1.0 along rows"))
        end
        allequal(typeof(m.x) for m in models) || @warn("The list of models have different type of their state vector x, this leads to poor performance. Turn off this warining by passing IMM(..., check=false)")
        allequal(typeof(m.R) for m in models) || @warn("The list of models have different type of their state vector x, this leads to poor performance. Turn off this warining by passing IMM(..., check=false)")
        allequal(m.Ts for m in models) || throw(ArgumentError("All models must have the same sampling time Ts"))
    end
    T = eltype(models[1].d0)
    μT = T.(μ)
    x = sum(i->μT[i]*models[i].x, eachindex(models))
    R = sum(i->μT[i]*models[i].R, eachindex(models))
    new_x = [copy(model.x) for model in models]
    new_R = [copy(model.R) for model in models]
    Pt = P isa AbstractMatrix ? nothing : zeros(eltype(μT), N, N)
    IMM(models, P, x, R, μT, copy(μT), p, new_x, new_R, interact, names, Pt, false)
end

# The transition matrix for the transition from time t to t + Ts. The result is stored if P is not a matrix
function evaluate_transition_matrix!(imm::IMM, u, p = parameters(imm), t = index(imm.models[1])*imm.Ts)
    imm.P isa AbstractMatrix && return imm.P
    copy!(imm.Pt, get_mat(imm.P, imm.x, u, p, t))
    imm.Pt_evaluated = true
    imm.Pt
end

# The transition matrix of the most recent prediction
current_transition_matrix(imm::IMM) = imm.P isa AbstractMatrix ? imm.P : imm.Pt

function Base.getproperty(imm::IMM, s::Symbol)
    s ∈ fieldnames(typeof(imm)) && return getfield(imm, s)
    if s === :Ts
        return getfield(imm, :models)[1].Ts
    else
        throw(ArgumentError("$(typeof(imm)) has no property named $s"))
    end
end


"""
    interact!(imm::IMM, u = nothing, p = parameters(imm), t = index(imm.models[1])*imm.Ts)

The interaction step of the IMM filter updates the state and covariance of each internal model based on the mixing probabilities `imm.μ` and the transition probability matrix `imm.P`. The arguments `u, p, t` are used only if `imm.P` is a function or a time-varying matrix, and must then be the same as those passed to [`predict!`](@ref).

Models with small mixing probabilities will have their states and covariances updated more towards the states and covariances of models with higher mixing probabilities, and vice versa.
"""
function interact!(imm::IMM, u = nothing, p = parameters(imm), t = index(imm.models[1])*imm.Ts)
    (; μ, models, new_x, new_R) = imm
    P = evaluate_transition_matrix!(imm, u, p, t)
    @assert sum(μ) ≈ 1.0
    cj = P'μ
    for j in eachindex(models)
        if iszero(cj[j]) # Filter has died, we let it evolve on its own
            new_x[j] = models[j].x
            new_R[j] = models[j].R
            continue
        else
            @bangbang new_x[j] .= 0 .* new_x[j]
            @bangbang new_R[j] .= 0 .* new_R[j]
        end
        for i = eachindex(models)
            μij = calc_μij(P[i,j], μ[i], cj[j])
            @bangbang new_x[j] .+= μij .* models[i].x
        end
        for i = eachindex(models)
            μij = calc_μij(P[i,j], μ[i], cj[j])
            if !iszero(μij)
                d = models[i].x - new_x[j]
                @bangbang new_R[j] .+= symmetrize(μij .* (d * d' .+  models[i].R))
            end
        end
    end
    for (model, x, R) in zip(models, new_x, new_R)
        @bangbang model.x .= x
        @bangbang model.R .= R
    end

    nothing
end

function calc_μij(P, μ, cj)
    P*μ/cj # This overflows for Dual numbers when cj has extremely small values
end

# Vararg{Any,N} forces specialization on the types of p and t
function predict!(imm::IMM, u, args::Vararg{Any,N}; kwargs...) where N
    evaluate_transition_matrix!(imm, u, args...) # Also used by the following call to correct!
    for (model,μ) in zip(imm.models, imm.μ)
        # iszero(μ) && continue # Filter has died
        predict!(model, u, args...; kwargs...)
    end
end



"""
    ll, lls, rest = correct!(imm::IMM, u, y, args; kwargs)

The correct step of the IMM filter corrects each model with the measurements `y` and control input `u`. The mixing probabilities `imm.μ` are updated based on the likelihood of each model given the measurements and the transition probability matrix `P`.

The returned tuple consists of the log-likelihood `ll` of the measurement, the vector `lls` of log-likelihoods of the individual models, and an array of the rest of the return values from the correct step of each model. `ll` is the log-likelihood of the mixture, `log(sum(exp.(lls) .* μp))`, where `μp = P'μ` are the predicted mode probabilities.

If the measurement `y` is missing (see [`LowLevelParticleFilters.ismissing_measurement`](@ref)), the correction of the individual models is skipped and the mode probabilities are propagated by the transition probability matrix only.
"""
function correct!(imm::IMM, u, y, args::Vararg{Any,N}; expnormalize = true, kwargs...) where N
    (; μ, models) = imm
    if !(imm.P isa AbstractMatrix || imm.Pt_evaluated) # No preceding prediction
        evaluate_transition_matrix!(imm, u, args...)
    end
    P = current_transition_matrix(imm)
    lls = zeros(eltype(imm.x), length(models))
    rest = []
    # For a missing measurement, the mode probabilities are propagated by the transition matrix only
    if !(y === missing || ismissing_measurement(y))
        for (j, model) in enumerate(models)
            # if iszero(μ[j]) # Filter has died
            #     # QUESTION: we may want to keep updating the filter, maybe make it an option?
            #     lls[j] = eltype(imm.x)(-Inf)
            #     push!(rest, [])
            #     continue
            # end
            lls[j], others... = correct!(model, u, y, args...; kwargs...)
            push!(rest, others)
        end
    end
    μP = P'μ

    # Naive formulas
    # new_μ = exp.(lls) .* μP
    # μ .= new_μ ./ sum(new_μ)

    # Rewrite exp.(lls) .* μP as exp.(lls .+ log.(μP)), after which we can identify lls .+ log.(μP) as w and μ as we from the particle-filter implementation. This may improve the numerics
    w = lls .+ log.(μP)
    ll = logsumexp!(w, μ)
    return ll, lls, rest
end

"""
    combine!(imm::IMM)

Combine the models of the IMM filter into a single state `imm.x` and covariance `imm.R`. This is done by taking a weighted average of the states and covariances of the individual models, where the weights are the mixing probabilities `μ`.
"""
function combine!(imm::IMM)
    (; μ, x, R, models) = imm
    @assert sum(μ) ≈ 1.0 "sum(μ) = $(sum(μ))"

    @bangbang x .= 0 .* x
    @bangbang R .= 0 .* R

    for (j, model) in enumerate(models)
        @bangbang x .+= μ[j] .* model.x
    end

    for (j, model) in enumerate(models)
        iszero(μ[j]) && continue
        d = model.x .- x
        @bangbang R .+= symmetrize(μ[j] .* (model.R .+ d * d'))
    end

    imm.x = x
    imm.R = R
    nothing
end


"""
    ll, lls, rest = update!(imm::IMM, u, y, p, t; correct_kwargs = (;), predict_kwargs = (;), interact = true)

The combined udpate for an [`IMM`](@ref) filter performs the following steps:
1. Correct each model with the measurements `y` and control input `u`.
2. Combine the models into a single state and covariance.
3. Interact the models to update their respective state and covariance.
4. Predict each model to the next time step.

This differs slightly from the udpate step of other filters, where at the end of an update the state of the filter is the one-step ahead _predicted_ value, whereas here each individual filter has a predicted state, but the [`combine!`](@ref) step of the IMM filter hasn't been performed on the predictions yet. The state of the IMM filter is thus ``x(t|t)`` and not ``x(t+1|t)`` like it is for other filters, and each filter internal to the IMM.

# Arguments:
- `correct_kwargs`: An optional named tuple of keyword arguments that are sent to [`correct!`](@ref).
- `predict_kwargs`: An optional named tuple of keyword arguments that are sent to [`predict!`](@ref).
- `interact`: Whether or not to run the interaction step.

# Returns
The same three-tuple as `correct!(imm::IMM, ...)`: the log-likelihood of the
mixture of models, the vector of individual model log-likelihoods, and an
array of the remaining return values from each model's `correct!`.
"""
function update!(imm::IMM, u, y, args::Vararg{Any,N}; correct_kwargs = (;), predict_kwargs = (;), interact = imm.interact) where N
    ll, lls, rest = correct!(imm, u, y, args...; correct_kwargs...)
    combine!(imm)
    interact && interact!(imm, u, args...)
    predict!(imm, u, args...; predict_kwargs...)
    ll, lls, rest
end

(imm::IMM)(args...; kwargs...) = update!(imm::IMM, args...; kwargs...)

function reset!(imm::IMM)
    (; models, μ0) = imm
    for model in models
        reset!(model)
    end
    imm.x = sum(i->μ0[i]*models[i].x, eachindex(models))
    imm.R = sum(i->μ0[i]*models[i].R, eachindex(models))
    imm.μ = copy(imm.μ0)
    imm.Pt_evaluated = false
    nothing
end


function sample_state(imm::IMM, p=parameters(kf); noise=true)
    sum(i->imm.μ[i]*sample_state(imm.models[i], p; noise=noise), eachindex(imm.models))
end
function sample_state(imm::IMM, x, u, p, t; noise=true)
    sum(i->imm.μ[i]*sample_state(imm.models[i], x, u, p, t; noise=noise), eachindex(imm.models))
end
function sample_measurement(imm::IMM, x, u, p, t; noise=true)
    sum(i->imm.μ[i]*sample_measurement(imm.models[i], x, u, p, t; noise=noise), eachindex(imm.models))
end
function measurement(imm::IMM)
    function imm_measurement(args...)
        sum(i->imm.μ[i]*measurement(imm.models[i])(args...), eachindex(imm.models))
    end
end
function dynamics(imm::IMM)
    function imm_dynamics(args...)
        sum(i->imm.μ[i]*dynamics(imm.models[i])(args...), eachindex(imm.models))
    end
end

particletype(imm::IMM) = typeof(imm.x)
covtype(imm::IMM) = typeof(imm.R)
state(imm::IMM) = imm.x
covariance(imm::IMM) = imm.R


"""
    forward_trajectory(imm::IMM, u, y, p = parameters(imm); interact = true)

When performing batch filtering using an [`IMM`](@ref) filter, one may
- Override the `interact` parameter of the filter
- Access the mode probabilities along the trajectory as the `sol.extra` field. This is a matrix of size `(n_modes, T)` where `T` is the length of the trajectory (length of `u` and `y`).

The returned solution object is of type [`KalmanFilteringSolution`](@ref) and has the following fields:
"""
function forward_trajectory(imm::IMM, u::AbstractVector, y::AbstractVector, p=parameters(imm); t = range(0, step=imm.Ts, length=length(y)), interact = imm.interact)
    sol, _ = _forward_trajectory_imm(imm, u, y, p, t, interact, Val(false))
    sol
end

# Internal implementation of forward_trajectory(::IMM). If `save_models = Val(true)`, the
# predicted and filtered estimates of each individual model, x^j(k|k-1), R^j(k|k-1), x^j(k|k) and
# R^j(k|k) (before and after the correction, but before the interaction), as well as the mixed
# (interacted) states that each model was propagated from in the prediction step, and the
# transition matrices, are stored and returned as well. These are required by the IMM smoother.
function _forward_trajectory_imm(imm::IMM, u::AbstractVector, y::AbstractVector, p, t, interact, ::Val{save_models}) where save_models
    reset!(imm)
    T    = length(y)
    x    = Array{particletype(imm)}(undef,T)
    xt   = Array{particletype(imm)}(undef,T)
    R    = Array{covtype(imm)}(undef,T)
    Rt   = Array{covtype(imm)}(undef,T)
    μ    = zeros(eltype(imm.μ), length(imm.μ), T)
    e    = similar(y, innovation_type(eltype(y), eltype(particletype(imm))))
    ll   = zero(eltype(particletype(imm)))
    if save_models
        xp = [Vector{typeof(m.x)}(undef, T) for m in imm.models] # Predicted x^j(k|k-1)
        Rp = [Vector{typeof(m.R)}(undef, T) for m in imm.models] # Predicted R^j(k|k-1)
        xf = [Vector{typeof(m.x)}(undef, T) for m in imm.models] # Filtered x^j(k|k)
        Rf = [Vector{typeof(m.R)}(undef, T) for m in imm.models] # Filtered R^j(k|k)
        xm = [Vector{typeof(m.x)}(undef, T) for m in imm.models] # Mixed states used in predict!
        Ps = Vector{typeof(current_transition_matrix(imm))}(undef, T) # Ps[k] refers to the transition from k to k+1
    end
    for k = 1:T
        ti = t[k]
        x[k]  = state(imm)      |> copy
        R[k]  = covariance(imm) |> copy
        if save_models
            for (j, model) in enumerate(imm.models)
                xp[j][k] = copy(model.x)
                Rp[j][k] = copy(model.R)
            end
        end
        lli, _ = correct!(imm, u[k], y[k], p, ti)
        ll += lli
        μ[:, k] .= imm.μ
        if save_models
            for (j, model) in enumerate(imm.models)
                xf[j][k] = copy(model.x)
                Rf[j][k] = copy(model.R)
            end
        end
        combine!(imm)
        yk = y[k]
        if yk === missing || ismissing_measurement(yk)
            e[k] = yk
        else
            yh = measurement(imm)(state(imm), u[k], p, ti)
            e[k] = yk .- yh
        end
        interact && interact!(imm, u[k], p, ti)
        if save_models
            for (j, model) in enumerate(imm.models)
                xm[j][k] = copy(model.x)
            end
        end
        xt[k] = state(imm)      |> copy
        Rt[k] = covariance(imm) |> copy
        predict!(imm, u[k], p, ti)
        if save_models
            Ps[k] = imm.P isa AbstractMatrix ? imm.P : copy(imm.Pt)
        end
    end
    sol = KalmanFilteringSolution(imm,u,y,x,xt,R,Rt,ll,e,nothing,nothing,μ,t)
    models_sol = save_models ? (; xp, Rp, xf, Rf, xm, Ps) : nothing
    sol, models_sol
end
