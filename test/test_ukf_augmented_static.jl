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

@testset "Regularization of the state covariance" begin
    mm = UKFMeasurementModel{Float64,false,false}(measurement, R2; nx = 3, ny = 2)
    kwargs = (; nu = 1, R1x = 0.01R1x)
    kf = UnscentedKalmanFilter{false,false,true,false}(dynamics_w, mm, R1w, d0; kwargs...)
    kfm = UnscentedKalmanFilter{false,false,true,false}(dynamics_w, mm, Matrix(R1w), d0; kwargs...)
    @test loglik(kf, u, y) ≈ loglik(kfm, u, y)
    @test step_allocations(kf, u[1], y[1]) == 0
end

end
