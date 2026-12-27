module AugmentedUKFTests # Separate namespace, since the file defines constants
using LowLevelParticleFilters, StaticArrays, LinearAlgebra, Test, Random
using LowLevelParticleFilters: SimpleMvNormal

const A = SA[0.9 0.1 0; 0 0.8 0.1; 0 0 0.95]
const Bw = SA[1.0 0; 0 0.5; 0.2 0]
dynamics(x, u, p, t) = A*x + SA[0.1sin(x[2]), u[1], 0]
measurement(x, u, p, t) = SA[x[1], x[3]]
dynamics_w(x, u, p, t, w) = dynamics(x, u, p, t) + (1 + 0.1cos(x[1]))*(Bw*w)
measurement_e(x, u, p, t, e) = measurement(x, u, p, t) + (1 + 0.1sin(x[2]))*e
const R1w = SA[0.02 0.005; 0.005 0.01]
const R1x = SMatrix{3,3}(0.01I)
const R2 = SA[0.1 0.02; 0.02 0.2]
const d0 = SimpleMvNormal(SA[1.0, 0, -1], SMatrix{3,3}(0.5I))

step!(kf, u, y) = (correct!(kf, u, y); predict!(kf, u); nothing)
step_allocations(kf, u, y) = (step!(kf, u, y); @allocated step!(kf, u, y))

rng = Xoshiro(1)
u = [SA[randn(rng)] for _ in 1:50]
y = [randn(rng, SVector{2}) for _ in 1:50]

# Reference with arrays of dynamic size and in-place functions, which uses the generic implementation of the augmentation
function reference(AUGD, AUGM, R1, R2)
    f! = AUGD ? ((xp, x, u, p, t, w) -> (xp .= dynamics_w(SVector{3}(x), u, p, t, SVector{2}(w)))) : ((xp, x, u, p, t) -> (xp .= dynamics(SVector{3}(x), u, p, t)))
    g! = AUGM ? ((y, x, u, p, t, e) -> (y .= measurement_e(SVector{3}(x), u, p, t, SVector{2}(e)))) : ((y, x, u, p, t) -> (y .= measurement(SVector{3}(x), u, p, t)))
    UnscentedKalmanFilter{true,true,AUGD,AUGM}(f!, g!, Matrix(R1), Matrix(R2), SimpleMvNormal(Vector(d0.μ), Matrix(d0.Σ)); nu = 1, ny = 2)
end

@testset "Augmented noise with static arrays, AUGD = $AUGD, AUGM = $AUGM" for AUGD in (false, true), AUGM in (false, true)
    R1 = AUGD ? R1w : R1x
    for (Q1, Q2) in ((R1, R2), (Diagonal(diag(R1)), Diagonal(diag(R2))))
        kf = UnscentedKalmanFilter{false,false,AUGD,AUGM}(AUGD ? dynamics_w : dynamics, AUGM ? measurement_e : measurement, Q1, Q2, d0; nu = 1, ny = 2)
        sol = forward_trajectory(kf, u, y)
        ref = forward_trajectory(reference(AUGD, AUGM, Q1, Q2), Vector.(u), Vector.(y))
        @test sol.ll ≈ ref.ll
        @test sol.xt ≈ ref.xt
        @test sol.R ≈ ref.R
        @test step_allocations(kf, u[1], y[1]) == 0
    end
end

@testset "Static state with covariance matrices of dynamic size" begin
    kf = UnscentedKalmanFilter{false,false,true,true}(dynamics_w, measurement_e, R1w, R2, d0; nu = 1, ny = 2)
    kfm = UnscentedKalmanFilter{false,false,true,true}(dynamics_w, measurement_e, Matrix(R1w), Matrix(R2), d0; nu = 1, ny = 2)
    @test loglik(kf, u, y) ≈ loglik(kfm, u, y)
end

@testset "Triangular covariance, only the upper triangle is used" begin
    kf(R1) = UnscentedKalmanFilter{false,false,true,false}(dynamics_w, measurement, R1, R2, d0; nu = 1, ny = 2)
    for R in (UpperTriangular(R1w), SA[0.02 0.005; 0 0.01])
        @test loglik(kf(R), u, y) ≈ loglik(kf(R1w), u, y)
    end
end

@testset "Functions restricted to Vector with covariance matrices of dynamic size" begin
    f(x::Vector, u, p, t, w::Vector) = 0.9x + w
    g(x::Vector, u, p, t, e::Vector) = x + e
    kf = UnscentedKalmanFilter{false,false,true,true}(f, g, [1.0;;], [1.0;;], SimpleMvNormal([0.0], [1.0;;]); nu = 0, ny = 1)
    @test isfinite(loglik(kf, u, [[0.1] for _ in u]))
end

@testset "User-provided covariance function that modifies its argument" begin
    function cov!(xs, m, w)
        x0 = popfirst!(xs)
        w.wc*(x0 - m)*(x0 - m)' + w.wci*sum(x -> (x - m)*(x - m)', xs)
    end
    kf(; kwargs...) = UnscentedKalmanFilter{false,false,true,false}(dynamics_w, UKFMeasurementModel{Float64,false,false}(measurement, R2; nx = 3, ny = 2), R1w, d0; nu = 1, kwargs...)
    @test loglik(kf(state_cov = cov!), u, y) ≈ loglik(kf(), u, y)
end

@testset "User-provided in-place factorization" begin
    factor!(R) = (R[1, 1] += 0; cholesky!(R))
    kf = UnscentedKalmanFilter{false,false,true,true}(dynamics_w, measurement_e, R1w, R2, d0; nu = 1, ny = 2)
    kfc = UnscentedKalmanFilter{false,false,true,true}(dynamics_w, UKFMeasurementModel{Float64,false,true}(measurement_e, R2; nx = 3, ny = 2), R1w, d0; nu = 1, cholesky! = factor!)
    @test loglik(kfc, u, y) ≈ loglik(kf, u, y)
end

@testset "Negative center weight, state dimension $n" for n in (3, 9)
    for (AUGD, f) in ((true, (x, u, p, t, w) -> x + w), (false, (x, u, p, t) -> x))
        kf = UnscentedKalmanFilter{false,false,AUGD,false}(f, (x, u, p, t) -> x[SA[1]], SMatrix{n,n}(1.0I), SA[1.0;;], SimpleMvNormal(zeros(SVector{n}), SMatrix{n,n}(1.0I)); nu = 0, ny = 1, weight_params = LowLevelParticleFilters.WikiParams())
        predict!(kf, u[1])
        @test kf.R ≈ 2I(n)
    end
end

@testset "Factorization failure" begin
    for (AUGD, f, R1) in ((true, dynamics_w, -R1w), (false, dynamics, R1x))
        kf = UnscentedKalmanFilter{false,false,AUGD,false}(f, measurement, R1, R2, d0; nu = 1, ny = 2)
        AUGD || (kf.R = -kf.R)
        @test_throws FilterPosDefException predict!(kf, u[1])
    end
end

@testset "Regularization of the state covariance" begin
    mm = UKFMeasurementModel{Float64,false,false}(measurement, R2; nx = 3, ny = 2)
    kwargs = (; nu = 1, R1x = 0.01R1x)
    kf = UnscentedKalmanFilter{false,false,true,false}(dynamics_w, mm, R1w, d0; kwargs...)
    kfm = UnscentedKalmanFilter{false,false,true,false}(dynamics_w, mm, Matrix(R1w), d0; kwargs...)
    @test loglik(kf, u, y) ≈ loglik(kfm, u, y)
    @test step_allocations(kf, u[1], y[1]) == 0
end

end
