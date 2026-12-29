using LowLevelParticleFilters
import LowLevelParticleFilters: SimpleMvNormal
using Test, Random, LinearAlgebra, Statistics, StaticArrays, Distributions, Plots
Random.seed!(0)


eye(n) = SMatrix{n,n}(1.0I(n))
nx = 2 # Dinemsion of state
nu = 2 # Dinemsion of input
ny = 2 # Dinemsion of measurements

d0 = SimpleMvNormal(@SVector(randn(nx)), I(nx))   # Initial state Distribution
du = SimpleMvNormal(zeros(nu), I(nu)) # Control input distribution

# Define random linenar state-space system
Tr = randn(nx,nx)
const _A = SA[0.99 0.1; 0 0.2]
const _B = @SMatrix [-0.7400216956683083 1.6097265310456392; -1.4384539113366408 1.7467811974822818]
const _C = SMatrix{ny,ny}(eye(ny))
# C = SMatrix{p,n}([1 1])

R2 = eye(ny)

T    = 40 # Number of time steps

## Filters are identical =======================================================
kf1   = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)
kf2   = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)
x,u,y = LowLevelParticleFilters.simulate(kf1,T,du) # Simuate trajectory using the model in the filter

μ = [0.5,0.5]
P = [0.5 0.5; 0.5 0.5]
imm = IMM([kf1,kf2], P, μ)

reset!(imm)
for i = 1:T
    update!(imm, u[i], y[i])
    @test kf1.x ≈ kf2.x
    @test kf1.R ≈ kf2.R
    @test imm.μ ≈ [0.5,0.5]
end
@test imm.μ ≈ (P^100)[1,:]


## One filter is garbage =======================================================
kf1   = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)
kf2   = KalmanFilter(10000*_A, _B, _C, 0, eye(nx), 100R2, d0)

μ = [0.5,0.5]
P = [0.5 0.5; 0.5 0.5]
imm = IMM([kf1,kf2], P, μ)

reset!(imm)
for i = 1:T
    update!(imm, u[i], y[i])
    # @show imm.x, kf1.x, kf2.x
    # @show imm.μ
    @test imm.μ[1] > 0.95
    @test sum(imm.μ) ≈ 1.0
end


## One Mode is always left immedeately =========================================
kf1   = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)
kf2   = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)

μ = [0.5,0.5]
P = [0.5 0.5; 1 0]
imm = IMM([kf1,kf2], P, μ)

reset!(imm)
for i = 1:T
    update!(imm, u[i], y[i])
    # @show imm.x, kf1.x, kf2.x
    # @show imm.μ
    # @test imm.μ[1] > 0.95
    @test sum(imm.μ) ≈ 1.0
end
s1(x) = x ./ sum(x)
@test imm.μ ≈ (P^100)[1,:] # Two ways of testing the same thing
@test imm.μ ≈ s1(eigvecs(P')[:,2])

## One Mode is sticky ==========================================================
kf1   = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)
kf2   = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)

μ = [0.5,0.5]
P = [0.5 0.5; 0 1]
imm = IMM([kf1,kf2], P, μ)

reset!(imm)
for i = 1:T
    update!(imm, u[i], y[i])
    # @show imm.x, kf1.x, kf2.x
    # @show imm.μ
    @test kf1.x ≈ kf2.x
    @test kf1.R ≈ kf2.R
    @test imm.μ[1] ≈ 0.5^(i+1) # The probability of the first mode should decrease exponentially
    @test sum(imm.μ) ≈ 1.0
end

## One Mode is sticky but the sticky-mode filter is bad ========================
kf1   = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)
kf2   = KalmanFilter(10000*_A, _B, _C, 0, eye(nx), 100R2, d0)

μ = [0.5,0.5]
P = [0.5 0.5; 0 1]
imm = IMM([kf1,kf2], P, μ)

reset!(imm)
for i = 1:T
    update!(imm, u[i], y[i])
    # @show imm.x, kf1.x, kf2.x
    # @show imm.μ
    @test imm.μ[1] > (i == 1 ? 0.8 : 0.99)
    @test sum(imm.μ) ≈ 1.0
end


## Transition matrix as a function ============================================
# The filters are identical, the mode probabilities are thus determined by the transition matrices only.
# The first correction uses the matrix at time 0, after which the matrix of the preceding prediction is used
Pfun(x, u, p, t) = (a = p*(1 + sin(t))/2 + 0.01abs(u[1]); SA[1-a a; 0.3 0.7])
imm = IMM([deepcopy(kf1), deepcopy(kf1)], Pfun, [0.5, 0.5]; p = 0.4)
sol = forward_trajectory(imm, u, y)
let μ = [0.5, 0.5]
    for k = 1:T
        j = max(k-1, 1)
        μ = Pfun(0, u[j], 0.4, j-1)'μ
        @test sol.extra[:, k] ≈ μ
    end
end
reset!(imm)
foreach((u, y) -> update!(imm, u, y), u, y) # Default values of p and t
@test imm.μ ≈ sol.extra[:, end]
@test_throws ArgumentError predict!(IMM([kf1, kf1], (x, u, p, t) -> ones(1, 2), [0.5, 0.5]), u[1])

## Various functions
x,u,y = simulate(imm, T, du) # Simulate the IMM

sol = forward_trajectory(imm, u, y) # Forward trajectory

## update! return value =======================================================
# Regression test: update!(::IMM, ...) must return (ll, lls, rest) matching
# correct!(::IMM, ...), not the 2-tuple it used to silently produce.
kf1 = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)
kf2 = KalmanFilter(_A, _B, _C, 0, eye(nx), R2, d0)
imm_ret = IMM([kf1,kf2], [0.5 0.5; 0.5 0.5], [0.5,0.5])
reset!(imm_ret)
ret = update!(imm_ret, u[1], y[1])
@test length(ret) == 3
ll_u, lls_u, rest_u = ret
@test ll_u isa Real
@test lls_u isa AbstractVector && length(lls_u) == 2
@test rest_u isa AbstractVector && length(rest_u) == 2
@test ll_u ≈ log(sum(exp, lls_u .+ log.([0.5, 0.5])))

plot(sol, plotx = true, plotxt=true, plotu=true, ploty=true, plotyh=true, plotyht=true, plote=true, plotR=true, plotRt=true)