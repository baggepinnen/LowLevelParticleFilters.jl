module StaticAllocationTests # Separate namespace, since the file defines constants
using LowLevelParticleFilters, SeeToDee, StaticArrays, LinearAlgebra, Test
using LowLevelParticleFilters: SimpleMvNormal

const R1 = SA[0.1 0.02; 0.02 0.1]
const R2 = SA[0.1 0.0; 0.0 0.2]
const d0 = SimpleMvNormal(SA[1.0, 1.0], R1)
const u = SA[0.1]
const y = SA[1.5, 0.5]

continuous_dynamics(x, u, p, t) = SA[-0.1x[1] + 0.1x[2] + u[1], -0.2sin(x[2])]
measurement(x, u, p, t) = SA[x[1]^2 + x[2], sin(x[1])]

predict_allocations(kf) = (predict!(kf, u); @allocated predict!(kf, u))
correct_allocations(kf) = (correct!(kf, u, y, nothing, 0.0); @allocated correct!(kf, u, y, nothing, 0.0))

@testset "UnscentedKalmanFilter with a SeeToDee integrator" begin
    dynamics = SeeToDee.Rk4(continuous_dynamics, 0.1)
    @test dynamics isa Function # Julia does not by default specialize on arguments of this type
    kf = UnscentedKalmanFilter(dynamics, measurement, R1, R2, d0; nu = 1, ny = 2)
    @test predict_allocations(kf) == 0
end

@testset "IEKFMeasurementModel, R12 = $R12" for R12 in (nothing, 0.1R1)
    mm = IEKFMeasurementModel{Float64,false}(measurement, R2; nx = 2, ny = 2, R12)
    @test all(isconcretetype, fieldtypes(typeof(mm)))
    kf = ExtendedKalmanFilter(continuous_dynamics, mm, R1, d0; nu = 1)
    @test correct_allocations(kf) == 0
end

@testset "The keyword argument dynamics overrides the dynamics of the filter, IPD = $IPD, AUGD = $AUGD" for IPD in (false, true), AUGD in (false, true)
    function make_dynamics(a)
        f(x, u, p, t) = a*x + SA[0.0, u[1]]
        f(x, u, p, t, w) = f(x, u, p, t) + w
        f!(xp, x, u, p, t, w...) = (xp .= f(SVector{2}(x), u, p, t, SVector{2}.(w)...); nothing)
        IPD ? f! : f
    end
    R1i, d0i = IPD ? (Matrix(R1), SimpleMvNormal(Vector(d0.μ), Matrix(d0.Σ))) : (R1, d0)
    make_filter(a) = UnscentedKalmanFilter{IPD,false,AUGD,false}(make_dynamics(a), measurement, R1i, R2, d0i; nu = 1, ny = 2)
    kf, kf_ref = make_filter(0.9), make_filter(0.5)
    predict!(kf, u; dynamics = make_dynamics(0.5))
    predict!(kf_ref, u)
    @test kf.x ≈ kf_ref.x
    @test kf.R ≈ kf_ref.R
    @test kf.x ≈ 0.5d0.μ + SA[0.0, u[1]]
end

@testset "UnscentedKalmanFilter with augmented dynamics, noise covariance of type $(typeof(Rw))" for Rw in (SA[0.1;;], [0.1;;], Diagonal([0.1]))
    n = 10
    f(x, u, p, t, w) = 0.9x + 0.1sin.(x) .+ u[1] .+ w[1]
    make_filter(Rw, convert) = UnscentedKalmanFilter{false,false,true,false}(f, measurement, Rw, convert(R2), SimpleMvNormal(convert(ones(SVector{n})), convert(SMatrix{n,n}(0.1I))); nu = 1, ny = 2)
    kf_ref = make_filter(SA[0.1;;], identity)
    @test predict_allocations(kf_ref) == 0
    kf = make_filter(Rw, Array)
    @test predict_allocations(kf) < 10_000
    @test kf.x ≈ kf_ref.x
    @test kf.R ≈ kf_ref.R
end

@testset "UnscentedKalmanFilter without noise inputs" begin
    f(x, u, p, t, w) = 0.9x .+ u[1] .+ sum(w)
    kf = UnscentedKalmanFilter{false,false,true,false}(f, measurement, zeros(0, 0), R2, d0; nu = 1, ny = 2)
    predict!(kf, u)
    @test kf.x ≈ 0.9d0.μ .+ u[1]
    @test kf.R ≈ 0.81R1
end

@testset "Keyword arguments of the UnscentedKalmanFilter" begin
    f(x, u, p, t, w) = 0.9x .+ u[1] .+ w
    ukf(args...; kwargs...) = UnscentedKalmanFilter{false,false,true,false}(f, args..., d0; nu = 1, ny = 2, kwargs...)
    mm = LinearMeasurementModel(SA[1.0 0; 0 1], 0, R2)
    @test_throws MethodError ukf(measurement, R1, R2; unknown = 1)
    @test_throws MethodError ukf(mm, R1; unknown = 1)
    @test_throws ArgumentError ukf(mm, R1; nx = 3)
    kf = ukf(measurement, (x, u, p, t) -> R1, R2; nw = 2, nx = 2, R1x = 0.1R1, innovation = (y, yh) -> 2(y - yh))
    @test kf.nw == 2
    @test kf.R1x == 0.1R1
    @test kf.innovation(2, 1) == 2
end

# The compilation time is large if a generated dynamics function is compiled also for a form that the filter does not use
const noise_inputs = Int[]
@generated recording_dynamics(x, u, p, t, w...) = (push!(noise_inputs, length(w)); :(0.9x + sin.(x) + w[1]))
@testset "estimate_nonlinear_directions compiles only the augmented dynamics" begin
    kf = UnscentedKalmanFilter{false,false,true,false}(recording_dynamics, measurement, R1, R2, d0; nu = 1, ny = 2)
    estimate_nonlinear_directions(forward_trajectory(kf, fill(u, 3), fill(y, 3)); N = 2)
    @test unique(noise_inputs) == [1]
end

end
