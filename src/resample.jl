effective_particles(pf) = effective_particles(expweights(pf))
effective_particles(we::AbstractVector) = 1/sum(abs2, we)


function shouldresample(pf::AbstractParticleFilter)
    resample_threshold(pf) == 1 && (return true)
    th      = num_particles(pf)*resample_threshold(pf)
    ne = effective_particles(pf)
    return ne < th
end

"""
    resample([rng], pf::AbstractParticleFilter, M = num_particles(pf))
    resample([rng], strategy::Type{<:ResamplingStrategy}, we, [j, bins], M = length(we))

Draw `M` ancestor indices according to the weights `we`. The random numbers are drawn from `rng`, which defaults to `rng(pf)` when a filter is provided, and to `Random.default_rng()` otherwise.
"""
resample(pf::AbstractParticleFilter, M::Int=num_particles(pf)) = resample(rng(pf), pf, M)
# The resampling strategy is stored as a DataType and is dispatched on at run time, the type assertions keep the result inferable
resample(rng::AbstractRNG, pf::AbstractParticleFilter, M::Int=num_particles(pf)) = resample(rng, resampling_strategy(pf), expweights(pf), state(pf).j, state(pf).bins, M)::typeof(state(pf).j)
resample(T::Type{<:ResamplingStrategy}, s::PFstate, M::Int=num_particles(s)) = resample(Random.default_rng(), T, s, M)
resample(rng::AbstractRNG, T::Type{<:ResamplingStrategy}, s::PFstate, M::Int=num_particles(s)) = resample(rng, T, s.we, s.j, s.bins, M)::typeof(s.j)
resample(T::Type{<:ResamplingStrategy}, we::AbstractVector, M::Int=length(we)) = resample(Random.default_rng(), T, we, M)
resample(rng::AbstractRNG, T::Type{<:ResamplingStrategy}, we::AbstractVector, M::Int=length(we)) = resample(rng, T, we, zeros(Int,M), zeros(length(we)), M)::Vector{Int}
for S in (ResampleSystematic, ResampleStratified, ResampleResidual)
    @eval resample(T::Type{$S}, we, j, bins, M = length(we)) = resample(Random.default_rng(), T, we, j, bins, M)
end
# Strategies that implement only resample(::Type{S}, we, j, bins, M) draw from their own source of randomness
resample(::AbstractRNG, T::Type{<:ResamplingStrategy}, we, j, bins, M = length(we)) = resample(T, we, j, bins, M)
resample(we::AbstractArray) = resample(ResampleSystematic,we)
resample(rng::AbstractRNG, we::AbstractArray) = resample(rng, ResampleSystematic, we)

function resample(rng::AbstractRNG, ::Type{ResampleSystematic}, we, j, bins, M = length(we))
    N = length(we)
    bins[1] = we[1]
    for i = 2:N
        bins[i] = bins[i-1] + we[i]
    end
    W = bins[N]
    r = rand(rng)*W/M
    s = range(r, step=W/M, length=M)
    bo = 1
    for i = 1:M
        @inbounds for b = bo:N
            if s[i] < bins[b] || b == N # b == N guards against rounding in s[M] ≥ bins[N]
                j[i] = b
                bo = b
                break
            end
        end
    end
    return j
end

function resample(rng::AbstractRNG, ::Type{ResampleStratified}, we, j, bins, M = length(we))
    N = length(we)
    bins[1] = we[1]
    for i = 2:N
        bins[i] = bins[i-1] + we[i]
    end

    # u_i = (i - 1 + rand(rng)) / M
    bo = 1

    for i = 1:M
        u = (i - 1 + rand(rng)) / M * bins[N]  # scale to sum(weights)

        @inbounds for b = bo:N
            if u < bins[b]
                j[i] = b
                bo = b
                break
            end
        end
    end

    return j
end

function resample(rng::AbstractRNG, ::Type{ResampleResidual}, we, j, bins, M = length(we))
    N = length(we)

    wsum = zero(eltype(we))
    @inbounds for i = 1:N
        wsum += we[i]
    end

    inv_wsum = 1 / wsum

    num = 0

    @inbounds for i = 1:N
        nw = we[i] * inv_wsum * M
        cnt = floor(Int, nw)
        bins[i] = nw - cnt   # store residual weight

        for k = 1:cnt
            num += 1
            j[num] = i
        end
    end

    if num == M
        return j
    end

    rsum = zero(eltype(we))
    @inbounds for i = 1:N
        rsum += bins[i]
    end

    inv_rsum = 1 / rsum
    @inbounds for i = 1:N
        bins[i] *= inv_rsum
    end

    bins[1] = bins[1]
    @inbounds for i = 2:N
        bins[i] += bins[i-1]
    end

    @inbounds for m = (num + 1):M
        u = rand(rng)

        for i = 1:N
            if u < bins[i]
                j[m] = i
                break
            end
        end
    end

    return j
end

# """
# There is probably lots of room for improvement here. All bins need not be formed in the beginning.
# One only has to keep 1 values, the current upper limit, no array needed.
# """
"""
    draw_one_categorical([rng], pf, w)

Draw an index using the random number generator `rng`, which defaults to `rng(pf)`.

Obs! This function expects log-weights
"""
draw_one_categorical(pf, w) = draw_one_categorical(rng(pf), pf, w)
function draw_one_categorical(rng::AbstractRNG, pf, w)
    bins = state(pf).bins
    logsumexp!(w,bins)
    for i = 2:length(w)
        bins[i] += bins[i-1]
    end
    @assert bins[end] ≈ 1 "All expweigths 0"
    s = rand(rng)*bins[end]
    # ind = findfirst(x->bins[x]>=s, 1:length(bins))
    midpoint = length(bins)÷2
    if s < bins[midpoint]
        for b = 1:midpoint
            if s <= bins[b]
                return b
            end
        end
    else
        for b = midpoint:length(bins)
            if s <= bins[b]
                return b
            end
        end
    end
    length(bins)
end

"""
    conditional_resample!(we, j, bins, rng = Random.default_rng())

Conditional multinomial resampling, used by the conditional particle filter of the [`ParticleGibbsSmoother`](@ref). The ancestors `j[1:N-1]` are drawn independently from the categorical distribution with the weights `we`, while `j[N] = N`, i.e., the reference particle in slot `N` is its own ancestor. `bins` is a work array of length `N`.
"""
function conditional_resample!(we, j, bins, rng = Random.default_rng())
    N = length(we)
    cumsum!(bins, we)
    W = bins[N]
    @inbounds for i = 1:N-1
        j[i] = min(searchsortedfirst(bins, W*rand(rng)), N)
    end
    j[N] = N
    j
end
