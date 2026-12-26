using LowLevelParticleFilters
using Test, Random, LinearAlgebra, Statistics, Test, StaticArrays
Random.seed!(0)


## KF

nx = 5 # Dimension of state
nu = 2 # Dimension of input
ny = 3 # Dimension of measurements


# Define linenar state-space system
const __A_ = 0.1*randn(nx, nx)
const __B_ = randn(nx, nu)
const __C_ = randn(ny,nx)
const __D_ = randn(ny,nu)

dynamics_l(x,u,p,t) = __A_*x .+ __B_*u
measurement_l(x,u,p,t) = __C_*x .+ __D_*u

R1 = I(nx)
R2 = I(ny)

T    = 200 # Number of time steps
kf   = KalmanFilter(__A_, __B_, __C_, 0, R1, R2)
skf = SqKalmanFilter(__A_, __B_, __C_, 0, R1, R2)
ukf = UnscentedKalmanFilter(dynamics_l, measurement_l, R1, R2; ny, nu)
ekf = ExtendedKalmanFilter(dynamics_l, measurement_l, R1, R2; nu)

U = [randn(nu) for _ in 1:T]
x,u,y = LowLevelParticleFilters.simulate(kf, U) # Simuate trajectory using the model in the filter

## Test mixing of measurement models ===========================================

mm_ukf = UKFMeasurementModel{Float64, false, false}(measurement_l, R2; nx, ny)
mm_ekf = EKFMeasurementModel{Float64, false}(measurement_l, R2; nx, ny)
mm_kf = LinearMeasurementModel(__C_, 0, R2; nx, ny)
mm = CompositeMeasurementModel(mm_ukf, mm_ekf, mm_kf)


mms = [mm_ukf, mm_ekf, mm_kf, mm]

for mm in mms
    @show nameof(typeof(mm))
    
    correct!(kf, mm, u[1], y[1])
    correct!(ekf, mm, u[1], y[1])
    correct!(ukf, mm, u[1], y[1])

    @test kf.x ≈ ekf.x ≈ ukf.x
    @test kf.R ≈ ekf.R ≈ ukf.R
end


## Filters with measurement models in them
using Plots
for mm in mms
    @show nameof(typeof(mm))

    ukf = UnscentedKalmanFilter(dynamics_l, mm, R1; ny, nu)
    ekf = ExtendedKalmanFilter(dynamics_l, mm, R1; nu)
    
    correct!(ekf, mm, u[1], y[1])
    correct!(ukf, mm, u[1], y[1])

    @test ekf.x ≈ ukf.x
    @test ekf.R ≈ ukf.R

    sol_ukf = forward_trajectory(ukf, u, y)
    sol_ekf = forward_trajectory(ekf, u, y)
    plot(sol_ukf, plotyh = true, plotyht=true, plote=true) # |> display
    plot(sol_ekf, plotyh = true, plotyht=true, plote=true) # |> display

    @test sol_ukf.x ≈ sol_ekf.x
    @test sol_ukf.xt ≈ sol_ekf.xt
    @test sol_ukf.R ≈ sol_ekf.R
    @test sol_ukf.Rt ≈ sol_ekf.Rt
    @test sol_ukf.e ≈ sol_ekf.e

    if mm isa CompositeMeasurementModel
        @test length(sol_ukf.e[1]) == 3ny
    end
end

## Test dynamic C/D matrices in LinearMeasurementModel
@testset "Dynamic C/D matrices in LinearMeasurementModel" begin
    # Test with functional C matrix
    C_func(x,u,p,t) = __C_
    mm_C_func = LinearMeasurementModel(C_func, __D_, R2; nx, ny)
    @test_nowarn correct!(kf, mm_C_func, u[1], y[1])

    # Test with functional D matrix
    D_func(x,u,p,t) = __D_
    mm_D_func = LinearMeasurementModel(__C_, D_func, R2; nx, ny)
    @test_nowarn correct!(kf, mm_D_func, u[1], y[1])

    # Verify consistency with standard KalmanFilter
    kf2 = KalmanFilter(__A_, __B_, __C_, __D_, R1, R2)
    sol_kf = forward_trajectory(kf2, u, y)

    ekf_mm = ExtendedKalmanFilter(dynamics_l, mm_C_func, R1; nu)
    sol_ekf_mm = forward_trajectory(ekf_mm, u, y)

    @test sol_kf.x ≈ sol_ekf_mm.x
end
@testset "LinearMeasurementModel, conditional distribution" begin
    # The posterior equals the distribution of x conditioned on y = C*x + D*u + e, where R12 is the cross-covariance of x and e
    R = SA[2.0 0.3 0.1; 0.3 1.0 -0.2; 0.1 -0.2 0.5]
    C = SA[1.0 0.5 0.0; 0.0 1.0 -1.0]
    D = SA[0.3; 0.1;;]
    R2 = SA[0.2 0.05; 0.05 0.3]
    x0, u, y = SA[1.0, -1.0, 0.5], SA[0.7], SA[0.4, 0.2]
    for R12 in (nothing, SA[0.05 0.0; 0.02 -0.03; 0.0 0.01]), array in (identity, Array)
        kf = KalmanFilter(array(SMatrix{3,3}(1.0I)), array(zeros(SMatrix{3,1})), array(C), 0, array(R), array(R2), LowLevelParticleFilters.SimpleMvNormal(array(x0), array(R)))
        mm = LinearMeasurementModel(array(C), array(D), array(R2); R12 = R12 === nothing ? nothing : array(R12))
        M = R12 === nothing ? zeros(3, 2) : R12
        Pxy = R*C' + M
        S = C*R*C' + C*M + M'C' + R2
        e = y - C*x0 - D*u
        res = correct!(kf, mm, array(u), array(y))
        @test res.S ≈ S
        @test res.e ≈ e
        @test res.K ≈ Pxy/S
        @test res.ll ≈ -(e'*(S\e) + logdet(S) + 2log(2π))/2
        @test kf.x ≈ x0 + Pxy*(S\e)
        @test kf.R ≈ R - Pxy*(S\Pxy')
        @test kf.R == kf.R'
    end
    # The innovation covariance is exactly symmetric also when R12 is provided
    I2 = SA[1.0 0.0; 0.0 1.0]
    kf = KalmanFilter(I2, zeros(SMatrix{2,1}), I2, 0, I2, I2, LowLevelParticleFilters.SimpleMvNormal(SA[0.0, 0.0], SA[1.0 0.1; 0.1 1.0]))
    @test issymmetric(correct!(kf, LinearMeasurementModel(I2, 0, I2; R12 = SA[0.0 0.01; 0.04 0.0]), SA[0.0], SA[0.0, 0.0]).S)
end
