using LowLevelParticleFilters, ForwardDiff, Distributions
const LLPF = LowLevelParticleFilters
using ControlSystemsBase
using StaticArrays, LinearAlgebra, Test
using Plots

nx = 2   # Dimension of state
nu = 1   # Dimension of input
ny = 1   # Dimension of measurements


# Define random linenar state-space system
A = SA[1 0.1
             0 1]
B = SA[0.0; 1;;]
C = SA[1 0.0]

R1 = LLPF.double_integrator_covariance(0.1) + 1e-6I
R2 = 1e-3I(1)

dynamics_ekf(x,u,p,t) = A*x .+ B*u
measurement_ekf(x,u,p,t) = C*x

T = 5000 # Number of time steps

d0 = MvNormal(randn(nx),2.0)   # Initial state Distribution
du = MvNormal(nu,1) # Control input distribution
kf = KalmanFilter(A, B, C, 0, R1, R2, d0, α=1.01)

kf2 = KalmanFilter(ss(A, B, C, 0, 1), R1, R2, d0, α=1.01)
@test kf2.A == kf.A
@test kf2.B == kf.B
@test kf2.C == kf.C
@test all(iszero, kf2.D)
@test kf2.R1 == kf.R1
@test kf2.R2 == kf.R2
@test kf2.d0 == kf.d0

ekf = LLPF.ExtendedKalmanFilter(kf, dynamics_ekf, measurement_ekf)
ekf2 = LLPF.ExtendedKalmanFilter(dynamics_ekf, measurement_ekf, R1, R2, d0; α=1.01, nu)
ukf = LLPF.UnscentedKalmanFilter(dynamics_ekf, measurement_ekf, R1, R2, d0; nu, ny=ny)
@test ekf2.kf.R1 == ekf.kf.R1
@test ekf2.kf.R2 == ekf.kf.R2
@test ekf2.kf.d0 == ekf.kf.d0
@test ukf.R1 == ekf.kf.R1
@test ukf.R2 == ekf.kf.R2
@test ukf.d0 == ekf.kf.d0


x,u,y = LLPF.simulate(kf,T,du)

@test kf.nx == nx
@test kf.nu == nu
@test kf.ny == ny

@test LowLevelParticleFilters.measurement(kf)(x[1],u[1],0,0) ≈ measurement_ekf(x[1],u[1],0,0)
@test LowLevelParticleFilters.dynamics(kf)(x[1],u[1],0,0) ≈ dynamics_ekf(x[1],u[1],0,0)


sol = forward_trajectory(kf, u, y)
sol2 = forward_trajectory(ekf, u, y)


# When the dynamics_ekf is linear, these should be the same
@test reduce(hcat, sol.x) ≈ reduce(hcat, sol2.x)
@test reduce(hcat, sol.xt) ≈ reduce(hcat, sol2.xt)
@test reduce(hcat, sol.R)  ≈ reduce(hcat, sol2.R)
@test reduce(hcat, sol.Rt) ≈ reduce(hcat, sol2.Rt)
@test sol.ll ≈ sol2.ll


## add nonlinear dynamics_ekf
dynamics_ekf2(x,u,p,t) = A*x - 0.01*sin.(x) .+ B*u
ekf = LLPF.ExtendedKalmanFilter(kf, dynamics_ekf2, measurement_ekf)
x,u,y = LLPF.simulate(ekf,T,du)

sol = forward_trajectory(kf, u, y)
sol2 = forward_trajectory(ekf, u, y)

@test norm(reduce(hcat, x .- sol.x)) > norm(reduce(hcat, x .- sol2.x))
@test norm(reduce(hcat, x .- sol.xt)) > norm(reduce(hcat, x .- sol2.xt))
@test sol.ll < 0.999*sol2.ll # using the ekf should improve ll (we add a small margin since it otherwise fails in about 1/10)

# plot(reduce(hcat, x)', layout=2, lab="True")
# plot!(reduce(hcat, sol.x)', lab="Kf")
# plot!(reduce(hcat, sol2.x)', lab="EKF")

smoothsol = smooth(ekf, u, y)
xT,RT,ll = smoothsol
@test norm(reduce(hcat, x .- xT)) < norm(reduce(hcat, x .- sol2.x)) # Smoothing solution better than filtering sol (normally around 8-20% better)
plot(smoothsol, plotS=true, plotSt=true, plotST=true, plotyht=true, plotyhT=true)


## Compare all
kf = KalmanFilter(A, B, C, 0, R1, R2, d0)
ekf = LLPF.ExtendedKalmanFilter(kf, dynamics_ekf, measurement_ekf)
ukf = LLPF.UnscentedKalmanFilter(dynamics_ekf, measurement_ekf, R1, R2, d0; nu, ny=ny)

x,u,y = LLPF.simulate(kf,20,du)



sol = forward_trajectory(kf, u, y)
sol2 = forward_trajectory(ekf, u, y)
sol3 = forward_trajectory(ukf, u, y)

@test reduce(hcat, sol.x) ≈ reduce(hcat, sol2.x)
@test reduce(hcat, sol.xt) ≈ reduce(hcat, sol2.xt)
@test reduce(hcat, sol.R)  ≈ reduce(hcat, sol2.R)
@test reduce(hcat, sol.Rt) ≈ reduce(hcat, sol2.Rt)
@test sol.ll ≈ sol2.ll

@test reduce(hcat, sol.x) ≈ reduce(hcat, sol3.x)
@test reduce(hcat, sol.xt) ≈ reduce(hcat, sol3.xt)
@test reduce(hcat, sol.R)  ≈ reduce(hcat, sol3.R)
@test reduce(hcat, sol.Rt) ≈ reduce(hcat, sol3.Rt)
@test sol.ll ≈ sol3.ll


xT,RT,ll = smooth(sol, kf, u, y)
xT2,RT2,ll2 = smooth(sol2, ekf, u, y)
xT3,RT3,ll3 = smooth(sol3, ukf, u, y)


# plot(reduce(hcat, x)', lab="true", layout=2)
# plot!(reduce(hcat, sol.xt)', lab="Filter")
# plot!(reduce(hcat, xT)', lab="Smoothed")

@test reduce(hcat, xT) ≈ reduce(hcat, xT2)
@test reduce(hcat, RT) ≈ reduce(hcat, RT2)

@test reduce(hcat, xT) ≈ reduce(hcat, xT3)
@test reduce(hcat, RT) ≈ reduce(hcat, RT3)

# Covariance should decrease by smoothing
@test all(reduce(hcat, vec.(RT)) .<= reduce(hcat, vec.(sol.R)))
@test all(reduce(hcat, vec.(RT)) .<= reduce(hcat, vec.(sol.Rt)))

@test all(reduce(hcat, vec.(RT2)) .<= reduce(hcat, vec.(sol2.R)))
@test all(reduce(hcat, vec.(RT2)) .<= reduce(hcat, vec.(sol2.Rt)))

@test all(reduce(hcat, vec.(RT3)) .<= reduce(hcat, vec.(sol3.R)))
@test all(reduce(hcat, vec.(RT3)) .<= reduce(hcat, vec.(sol3.Rt)))


@test norm(reduce(hcat, x .- xT)) < norm(reduce(hcat, x .- sol.x))
@test norm(reduce(hcat, x .- xT)) < norm(reduce(hcat, x .- sol.xt))

@test norm(reduce(hcat, x .- xT)) < norm(reduce(hcat, x .- sol2.x))
@test norm(reduce(hcat, x .- xT)) < norm(reduce(hcat, x .- sol2.xt))

@test norm(reduce(hcat, x .- xT)) < norm(reduce(hcat, x .- sol3.x))
@test norm(reduce(hcat, x .- xT)) < norm(reduce(hcat, x .- sol3.xt))



# plot(reduce(hcat, vec.(sol.Rt))', lab="Filter", layout=4)
# plot!(reduce(hcat, vec.(RT))', lab="Smoothed")


##
# using KalmanFilters
# # Process model
# F = kf.A
# # Process noise covariance
# Q = kf.R1
# # Measurement model
# H = kf.C
# # Measurement noise covariance
# R = kf.R2
# # Initial state and covariances
# x_init = kf.d0.μ
# P_init = kf.d0.Σ
# # Take first measurement
# mu = KalmanFilters.measurement_update(x_init, P_init, y[1], H, R)
# Rs = [mu.covariance]
# Xs = [mu.state]
# for i = 2:length(y)
#     tu = time_update(get_state(mu), get_covariance(mu), F, Q)
#     mu = measurement_update(get_state(tu), get_covariance(tu), y[i], H, R)
#     push!(Rs, mu.covariance)
#     push!(Xs, mu.state)
# end

# @test Rs ≈ sol.Rt
# @test Xs ≈ sol.xt # tested with sol = forward_trajectory(kf, 0 .* u, y)
measurement_ekf(x,u,p,t) = C*x

function error_dynamics(x,u,p,t)
    error()
end

ekf = LLPF.ExtendedKalmanFilter(kf, error_dynamics, measurement_ekf)
@test_throws ErrorException forward_trajectory(ekf, u, y)

@test_logs (:error,r"State estimation failed") forward_trajectory(ekf, u, y, debug=true)


## Test Square-root Extended Kalman Filter
@testset "SqExtendedKalmanFilter" begin
    # Setup
    nx = 2
    nu = 1
    ny = 1
    
    A = SA[1.0 0.1; 0 1]
    B = SA[0.0; 1.0;;]
    C = SA[1.0 0.0]
    
    R1 = SA[0.01 0; 0 0.01]
    R2 = SA[0.01;;]
    
    dynamics_test(x,u,p,t) = A*x .+ B*u
    measurement_test(x,u,p,t) = C*x
    
    d0 = MvNormal(SA[1.0, 0.0], SA[1.0 0; 0 1.0])
    
    # Create standard and square-root EKF
    kf_standard = KalmanFilter(A, B, C, 0, R1, R2, d0)
    ekf_standard = ExtendedKalmanFilter(kf_standard, dynamics_test, measurement_test)
    
    sqkf = SqKalmanFilter(A, B, C, 0, R1, R2, d0)
    sqekf = LLPF.SqExtendedKalmanFilter(sqkf, dynamics_test, measurement_test)
    
    # Test alternative constructors
    sqekf2 = LLPF.SqExtendedKalmanFilter(dynamics_test, measurement_test, R1, R2, d0; nu)
    @test sqekf2.kf.R1 ≈ sqekf.kf.R1
    @test sqekf2.kf.R2 ≈ sqekf.kf.R2
    
    # Generate test data
    T = 100
    du = MvNormal(nu, 0.1)
    x,u,y = simulate(kf_standard, T, du)
    
    # Test forward trajectory
    sol_standard = forward_trajectory(ekf_standard, u, y)
    sol_sq = forward_trajectory(sqekf, u, y)
    
    # For linear dynamics, results should be very close (allowing for numerical differences)
    @test reduce(hcat, sol_standard.x) ≈ reduce(hcat, sol_sq.x) rtol=1e-6
    @test reduce(hcat, sol_standard.xt) ≈ reduce(hcat, sol_sq.xt) rtol=1e-6
    
    # Covariances should match (sq version stores Cholesky factors)
    for i in 1:length(sol_sq.R)
        R_sq_cov = sol_sq.R[i]'*sol_sq.R[i]  # Convert Cholesky to covariance
        @test R_sq_cov ≈ sol_standard.R[i] rtol=1e-6
    end
    
    @test sol_standard.ll ≈ sol_sq.ll rtol=1e-6
    
    # Test with nonlinear dynamics
    dynamics_nonlinear(x,u,p,t) = A*x - 0.01*sin.(x) .+ B*u
    
    ekf_nl = ExtendedKalmanFilter(kf_standard, dynamics_nonlinear, measurement_test)
    sqekf_nl = LLPF.SqExtendedKalmanFilter(sqkf, dynamics_nonlinear, measurement_test)
    
    x_nl,u_nl,y_nl = simulate(ekf_nl, T, du)
    
    sol_nl_standard = forward_trajectory(ekf_nl, u_nl, y_nl)
    sol_nl_sq = forward_trajectory(sqekf_nl, u_nl, y_nl)
    
    # Results should be close but may differ slightly due to numerical differences
    @test reduce(hcat, sol_nl_standard.x) ≈ reduce(hcat, sol_nl_sq.x) rtol=1e-5
    @test reduce(hcat, sol_nl_standard.xt) ≈ reduce(hcat, sol_nl_sq.xt) rtol=1e-5
    @test abs(sol_nl_standard.ll - sol_nl_sq.ll) / abs(sol_nl_standard.ll) < 0.01  # Within 1% difference
    
    # Test smoothing
    xT_standard, RT_standard, ll_standard = smooth(ekf_nl, u_nl, y_nl)
    xT_sq, RT_sq, ll_sq = smooth(sqekf_nl, u_nl, y_nl)
    
    @test reduce(hcat, xT_standard) ≈ reduce(hcat, xT_sq) rtol=1e-5
    @test reduce(hcat, RT_standard) ≈ reduce(hcat, RT_sq) rtol=1e-4
    
    # Verify smoothing improves estimates
    @test norm(reduce(hcat, x_nl .- xT_sq)) < norm(reduce(hcat, x_nl .- sol_nl_sq.x))
    
    # Test with SMatrix (covers lines 61-63)
    R1_s = @SMatrix [0.01 0; 0 0.01]
    R2_s = @SMatrix [0.01;;]
    d0_s = MvNormal(@SVector([1.0, 0.0]), @SMatrix [1.0 0; 0 1.0])
    sqekf_smat = LLPF.SqExtendedKalmanFilter(dynamics_test, measurement_test, R1_s, R2_s, d0_s; nu)
    @test sqekf_smat.x isa SVector
    sol_smat = forward_trajectory(sqekf_smat, u[1:10], y[1:10])
    @test length(sol_smat.x) == 10
    
    # Test in-place dynamics (covers lines 103-106, 156-159)
    function dynamics_inplace!(xout, x, u, p, t)
        xout .= A*x .+ B*u
    end
    sqekf_ip = LLPF.SqExtendedKalmanFilter(dynamics_inplace!, measurement_test, R1, R2, d0; nu)
    sol_ip = forward_trajectory(sqekf_ip, u[1:10], y[1:10])
    @test length(sol_ip.x) == 10
    plot(sol_ip, plotS=true, plotSt=true, plotST=true, plotyht=true, plotyhT=true)
    
    # Test in-place measurement (covers lines 204-207)
    function measurement_inplace!(yout, x, u, p, t)
        yout .= C*x
    end
    sqekf_ipm = LLPF.SqExtendedKalmanFilter(dynamics_test, measurement_inplace!, R1, R2, d0; nu, ny=ny)
    sol_ipm = forward_trajectory(sqekf_ipm, u[1:10], y[1:10])
    @test length(sol_ipm.x) == 10
    plot(sol_ipm)
    
    # Test property access (covers lines 117-142)
    @test sqekf.nx == nx
    @test sqekf.nu == nu
    @test sqekf.ny == ny
    @test sqekf.dynamics === dynamics_test
    @test sqekf.measurement === measurement_test
    @test sqekf.x == sqekf.kf.x
    @test sqekf.R == sqekf.kf.R
    @test sqekf.t == sqekf.kf.t
    @test sqekf.Ts == sqekf.kf.Ts
    @test sqekf.p == sqekf.kf.p
    @test sqekf.α == sqekf.kf.α
    @test sqekf.d0 == sqekf.kf.d0
    @test sqekf.R1 == sqekf.kf.R1
    @test sqekf.R2 == sqekf.kf.R2
    
    # Test propertynames
    pnames = propertynames(sqekf)
    @test :dynamics ∈ pnames
    @test :measurement_model ∈ pnames
    
    # Test setproperty! (covers lines 135-138)
    sqekf_copy = LLPF.SqExtendedKalmanFilter(sqkf, dynamics_test, measurement_test)
    sqekf_copy.t = 5
    @test sqekf_copy.t == 5
    sqekf_copy.x = SA[2.0, 3.0]
    @test sqekf_copy.x ≈ SA[2.0, 3.0]
    
    # Test predict! with non-UpperTriangular R1 (covers lines 165-167)
    sqekf_test = LLPF.SqExtendedKalmanFilter(sqkf, dynamics_test, measurement_test)
    R1_full = Matrix(R1)
    predict!(sqekf_test, u[1], nothing, 0.0, R1=R1_full)
    
    # Test correct! with non-UpperTriangular R2 (covers lines 213-215)
    R2_full = Matrix(R2)
    res = correct!(sqekf_test, u[1], y[1], nothing, 0.0, R2=R2_full)
    @test haskey(res, :ll)
    @test haskey(res, :e)
    @test haskey(res, :K)
    
    # Test alternative smooth function (covers lines 289-293)
    smoothsol = smooth(sqekf_nl, u_nl, y_nl)
    xT_alt, RT_alt, ll_alt = smoothsol
    @test reduce(hcat, xT_alt) ≈ reduce(hcat, xT_sq) rtol=1e-5
    @test reduce(hcat, RT_alt) ≈ reduce(hcat, RT_sq) rtol=1e-4

    @test_nowarn simulate(sqekf_nl, 10, du)  # Just test it runs without error
    
    # Test with α != 1 (covers α branch in predict!)
    sqekf_alpha = LLPF.SqExtendedKalmanFilter(dynamics_test, measurement_test, R1, R2, d0; nu, α=1.01)
    sol_alpha = forward_trajectory(sqekf_alpha, u[1:10], y[1:10])
    @test length(sol_alpha.x) == 10
    
    # Test error in property access
    @test_throws ErrorException sqekf.nonexistent_property 

    plot(smoothsol, plotS=true, plotSt=true, plotST=true, plotyht=true, plotyhT=true)
end


## Test R12 cross-covariance support
# Based on Simon's "Optimal State Estimation" Example 7.1
@testset "ExtendedKalmanFilter with R12 cross-covariance" begin
    # System: x(k+1) = 0.8*x(k) + w(k), y(k) = x(k) + v(k)
    # With correlated noise: E[w*v'] = M = 0.25
    nx = 1
    nu = 1
    ny = 1

    A = SA[0.8;;]
    B = SA[0.0;;]
    C = SA[1.0;;]

    R1 = SA[1.0;;]
    R2 = SA[0.1;;]
    R12 = SA[0.25;;]  # Cross-covariance M

    dynamics_r12(x,u,p,t) = A*x
    measurement_r12(x,u,p,t) = C*x

    d0 = MvNormal(SA[0.0], SA[1.0;;])

    # Test 1: Construction with R12 - R12 is now stored in measurement_model
    kf = KalmanFilter(A, B, C, 0, R1, R2, d0)
    ekf_with_r12 = ExtendedKalmanFilter(kf, dynamics_r12, measurement_r12; R12)
    @test ekf_with_r12.measurement_model.R12 === R12
    @test ekf_with_r12.R12 === R12  # Via getproperty forwarding

    ekf_without_r12 = ExtendedKalmanFilter(kf, dynamics_r12, measurement_r12)
    @test ekf_without_r12.measurement_model.R12 === nothing

    # Test 2: Alternative constructor with R12
    ekf_alt = ExtendedKalmanFilter(dynamics_r12, measurement_r12, R1, R2, d0; nu, R12)
    @test ekf_alt.measurement_model.R12 === R12

    # Generate input sequence (not used since B=0, but needed for API)
    T = 50
    u = [SA[0.0] for _ in 1:T]


    # Test 3: Simulate with R12 (correlated noise) and compare filter performance
    x_sim, u_sim, y_sim = simulate(ekf_alt, u)

    # Compare filter performance with and without R12
    sol_with_r12 = forward_trajectory(ekf_with_r12, u_sim, y_sim)
    sol_without_r12 = forward_trajectory(ekf_without_r12, u_sim, y_sim)

    # Compute estimation-error variance
    var_with_r12 = var(sol_with_r12.xt .- x_sim)[]
    var_without_r12 = var(sol_without_r12.xt .- x_sim)[]

    # Filter using correct R12 should have lower estimation-error variance
    @test var_with_r12 < var_without_r12

    # Test 4: UKF with EKFMeasurementModel that has R12
    # The UKF can use EKFMeasurementModel for the correction step, which supports R12
    mm_ekf_r12 = LLPF.EKFMeasurementModel{Float64, false}(measurement_r12, R2; nx, ny, R12)
    ukf_ekf_mm = UnscentedKalmanFilter(dynamics_r12, mm_ekf_r12, R1, d0; nu, ny)

    sol_ukf_r12 = forward_trajectory(ukf_ekf_mm, u_sim, y_sim)
    var_ukf_r12 = var(sol_ukf_r12.xt .- x_sim)[]

    # UKF with EKFMeasurementModel+R12 should also have good performance
    @test var_ukf_r12 < var_without_r12

    # Test 5: UKF with LinearMeasurementModel that has R12
    mm_linear_r12 = LLPF.LinearMeasurementModel(C, SA[0.0;;], R2; ny, R12)
    ukf_linear_mm = UnscentedKalmanFilter(dynamics_r12, mm_linear_r12, R1, d0; nu, ny)

    sol_linear_r12 = forward_trajectory(ukf_linear_mm, u_sim, y_sim)
    var_linear_r12 = var(sol_linear_r12.xt .- x_sim)[]

    # UKF with LinearMeasurementModel+R12 should also have good performance
    @test var_linear_r12 < var_without_r12

    # Test 6: UKF with IEKFMeasurementModel that has R12
    mm_iekf_r12 = LLPF.IEKFMeasurementModel{Float64, false}(measurement_r12, R2; nx, ny, R12)
    ukf_iekf_mm = UnscentedKalmanFilter(dynamics_r12, mm_iekf_r12, R1, d0; nu, ny)

    sol_iekf_r12 = forward_trajectory(ukf_iekf_mm, u_sim, y_sim)
    var_iekf_r12 = var(sol_iekf_r12.xt .- x_sim)[]

    # UKF with IEKFMeasurementModel+R12 should also have good performance
    @test var_iekf_r12 < var_without_r12

    @info "Estimation-error variances:" var_with_r12 var_without_r12 var_ukf_r12 var_linear_r12 var_iekf_r12
end


@testset "Square-root filters with LinearMeasurementModel" begin
    A = SA[0.9 0.1; 0 0.8]
    B = SA[0.0; 1.0;;]
    dynamics(x, u, p, t) = A*x .+ 0.1 .* sin.(x) .+ B*u
    varying(M) = (x, u, p, t) -> (1 + 0.1sin(t))*M
    for convert_array in (identity, Array), time_varying in (false, true)
        a = convert_array
        R1, R2, R0 = a(SA[0.1 0.01; 0.01 0.1]), a(SA[0.2 0.05; 0.05 0.3]), a(SA[1.0 0.2; 0.2 1.0])
        C, D = a(SA[1.0 0; 0.5 1]), a(SA[0.3; 0.0;;])
        d0 = LLPF.SimpleMvNormal(a(SA[0.5, 0.0]), R0)
        mm = time_varying ? LinearMeasurementModel(varying(C), varying(D), R2) : LinearMeasurementModel(C, D, R2)
        u = [a(SA[sin(0.3k)]) for k in 1:50]
        y = [a(SA[cos(0.2k), sin(0.1k)]) for k in 1:50]
        reference = forward_trajectory(ExtendedKalmanFilter(dynamics, mm, R1, d0; nu = 1), u, y)
        sol = forward_trajectory(SqExtendedKalmanFilter(dynamics, mm, R1, d0; nu = 1), u, y)
        @test sol.ll ≈ reference.ll
        @test sol.xt ≈ reference.xt
        @test [R'R for R in sol.Rt] ≈ reference.Rt
        @test smooth(sol).xT ≈ smooth(reference).xT
        @test smooth(sol).RT ≈ smooth(reference).RT

        # Linear filter with a measurement model as argument
        kf = KalmanFilter(a(A), a(B), C, D, R1, R2, d0)
        sqkf = SqKalmanFilter(a(A), a(B), C, D, R1, R2, d0)
        # R2 differs from the matrix of the measurement model
        ret = correct!(kf, mm, u[1], y[1], nothing, 1.0; R2 = 2R2)
        for R2i in (2R2, UpperTriangular(cholesky(2R2).U))
            reset!(sqkf)
            retsq = correct!(sqkf, mm, u[1], y[1], nothing, 1.0; R2 = R2i)
            @test retsq.ll ≈ ret.ll
            @test retsq.K ≈ ret.K
            @test sqkf.x ≈ kf.x
            @test sqkf.R'sqkf.R ≈ kf.R
        end

        # Default values of p and t, after one prediction such that t is nonzero, and matrices provided as keyword arguments
        mmp = LinearMeasurementModel((x, u, p, t) -> (p.gain + t)*C, D, R2)
        p = (; gain = 0.5)
        for filter in (SqKalmanFilter(a(A), a(B), C, D, R1, R2, d0; p), SqExtendedKalmanFilter(dynamics, mm, R1, d0; nu = 1, p))
            linear = filter isa SqKalmanFilter
            ref = linear ? KalmanFilter(a(A), a(B), C, D, R1, R2, d0; p) : ExtendedKalmanFilter(dynamics, mm, R1, d0; nu = 1, p)
            for f in (filter, ref)
                predict!(f, u[1])
            end
            @test correct!(filter, mmp, u[1], y[1]).ll ≈ correct!(ref, mmp, u[1], y[1]).ll
            @test filter.x ≈ ref.x
            @test correct!(filter, mm, u[1], y[1]; Ct = 2C, Dt = 3D).ll ≈ correct!(ref, mm, u[1], y[1]; Ct = 2C, Dt = 3D).ll
            @test filter.x ≈ ref.x
        end

        # More measurements than state variables, and an IndexingMatrix
        CI = IndexingMatrix(a(SA[1, 2, 1]), 2)
        mmi = LinearMeasurementModel(CI, 0, a(SMatrix{3,3}(0.2I)))
        reset!(kf); reset!(sqkf)
        yi = a(SA[0.1, 0.2, 0.3])
        @test correct!(sqkf, mmi, u[1], yi).ll ≈ correct!(kf, mmi, u[1], yi).ll
        @test sqkf.x ≈ kf.x
        @test sqkf.R'sqkf.R ≈ kf.R

        mm12 = LinearMeasurementModel(C, D, R2; R12 = R2)
        @test_throws "R12" correct!(sqkf, mm12, u[1], y[1], nothing, 1.0)
    end
end

@testset "setproperty!" begin
    f(x,u,p,t) = 0.9x
    g(x,u,p,t) = x
    R = [1.0;;]
    for Filter in (LLPF.ExtendedKalmanFilter, LLPF.SqExtendedKalmanFilter)
        filter = Filter(f, g, R, R; nu = 0, ny = 1)

        # The filter is immutable, assignment of its own fields must result in an informative error
        for s in fieldnames(typeof(filter))
            @test_throws "immutable struct" setproperty!(filter, s, getfield(filter, s))
        end

        # Properties of the inner filter are assignable
        x, Rnew, t = [3.0], 2*filter.R, 4
        filter.x = x
        filter.R = Rnew
        filter.t = t
        @test filter.x == filter.kf.x == x
        @test filter.R == filter.kf.R == Rnew
        @test filter.t == filter.kf.t == t
    end
end
