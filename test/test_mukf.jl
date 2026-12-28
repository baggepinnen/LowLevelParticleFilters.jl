
using Test
using LinearAlgebra
using LowLevelParticleFilters
using Plots
using StaticArrays
using Random
using SeeToDee

# --- Recreate the RBPF tutorial system exactly ---
nxn, nxl, ny, nu = 1, 3, 2, 0
# Dynamics now returns [dn; dl] where dl=0 for parameter-only systems
fn(xn, u, p, t) = atan.(xn)
fn_mukf(xn, u, p, t) = [atan(xn[1]); SA[0.0, 0, 0]]
g_mukf(xn, u, p, t)  = [0.1 * xn[]^2 * sign(xn[]), 0.0]
An_mat = [1.0 0.0 0.0]
Al_mat = [ 1.0  0.3   0.0;
           0.0  0.92 -0.3;
           0.0  0.3   0.92 ]
A_mat = [An_mat; Al_mat]  # Combined A matrix for MUKF
Cl = [0.0 0.0 0.0;
      1.0 -1.0 1.0]
R1n_mat = [0.01;;]
R1l_mat = 0.01I(nxl)
R2_mat  = 0.1I(ny)
x0n = zeros(nxn); R0n = [1.0;;]
x0l = zeros(nxl); R0l = 0.01I(nxl)

d0n = LowLevelParticleFilters.SimpleMvNormal(x0n, R0n)
d0l = LowLevelParticleFilters.SimpleMvNormal(x0l, R0l)

# Unified initial distribution for MUKF
x0 = [x0n; x0l]
R0 = [R0n zeros(nxn, nxl); zeros(nxl, nxn) R0l]
d0 = LowLevelParticleFilters.SimpleMvNormal(x0, R0)

# Use package RBPF to generate consistent data
kf_lin = KalmanFilter(Al_mat, zeros(nxl,nu), Cl, 0, R1l_mat, R2_mat, d0l; ny, nu)
mm     = RBMeasurementModel(g_mukf, R2_mat, ny)

names = SignalNames(; x=["xnl", "xl1", "xl2", "xl3"], u=[], y=["y1", "y2"], name="RBPF_tutorial")
rbpf   = RBPF(300, kf_lin, fn, mm, R1n_mat, d0n; nu, An=An_mat, Ts=1.0, names)

T = 150
u_data = [zeros(nu) for _ in 1:T]
x_true, _, y_meas = simulate(rbpf, u_data)

# --- Run MUKF ---
# Create full R1 matrix from blocks
R1_full = [R1n_mat zeros(nxn, nxl); zeros(nxl, nxn) R1l_mat]
mukf = MUKF(dynamics=fn_mukf, nl_measurement_model=mm, A=A_mat, Cl=Cl, R1=R1_full, d0=d0, nxn=nxn, nu=nu, ny=ny)
display(mukf)
sol = forward_trajectory(mukf, u_data, y_meas)

plot(sol)
# Helpers
xn_true = [x_true[t][1] for t in 1:T]
xn_est  = [x[1] for x in sol.xt]  # First element is xn (nonlinear state)
rmse(v1, v2) = sqrt(sum((v1 .- v2).^2) / length(v1))

@testset "MUKF sanity" begin
    @test length(sol.xt) == T
    cov_mat = LowLevelParticleFilters.covariance(mukf)
    @test isposdef(cov_mat) # symmetric positive semi-def check (approx)
    @test rmse(xn_true, xn_est) < 1.0

    # Test that simulate works with MUKF
    x_sim, u_sim, y_sim = simulate(mukf, u_data[1:10])
    @test length(x_sim) == 10
    @test length(y_sim) == 10
end

@testset "MUKF with StaticArrays" begin
    # Create a smaller system with static arrays
    nxn_s, nxl_s, ny_s, nu_s = 1, 2, 2, 0
    # Dynamics now returns [dn; dl] where dl=0 for parameter-only systems
    fn_s(xn, u, p, t) = SVector{nxn_s + nxl_s}([atan.(xn)..., zeros(nxl_s)...])
    g_s(xn, u, p, t) = SVector{2}(0.1 * xn[]^2 * sign(xn[]), 0.0)

    An_s = @SMatrix [1.0 0.0]
    Al_s = @SMatrix [1.0 0.3; 0.0 0.92]
    A_s = [An_s; Al_s]  # Combined A matrix
    Cl_s = @SMatrix [0.0 0.0; 1.0 -1.0]
    R1n_s = @SMatrix [0.01]
    R1l_s = @SMatrix [0.01 0.0; 0.0 0.01]
    R2_s = @SMatrix [0.1 0.0; 0.0 0.1]

    x0n_s = @SVector zeros(nxn_s)
    R0n_s = @SMatrix [1.0]
    x0l_s = @SVector zeros(nxl_s)
    R0l_s = @SMatrix [0.01 0.0; 0.0 0.01]

    d0n_s = LowLevelParticleFilters.SimpleMvNormal(x0n_s, R0n_s)
    d0l_s = LowLevelParticleFilters.SimpleMvNormal(x0l_s, R0l_s)

    # Unified initial distribution for MUKF
    x0_s = SVector{nxn_s + nxl_s}([x0n_s..., x0l_s...])
    R0_s = [[R0n_s zeros(SMatrix{nxn_s,nxl_s})]; [zeros(SMatrix{nxl_s,nxn_s}) R0l_s]]
    d0_s = LowLevelParticleFilters.SimpleMvNormal(x0_s, R0_s)

    R1_s = [[R1n_s zeros(SMatrix{nxn_s,nxl_s})]; [zeros(SMatrix{nxl_s,nxn_s}) R1l_s]]
    mm_s = RBMeasurementModel(g_s, R2_s, ny_s)
    mukf_s = MUKF(dynamics=fn_s, nl_measurement_model=mm_s, A=A_s, Cl=Cl_s, R1=R1_s, d0=d0_s, nxn=nxn_s, nu=nu_s, ny=ny_s)

    # Verify types
    @test mukf_s.x isa SVector
    @test mukf_s.R isa SMatrix
    @test mukf_s.xn isa SVector  # Property accessor
    @test mukf_s.xl isa SVector  # Property accessor
    @test mukf_s.sigma_point_cache.x0[1] isa SVector

    # Test filtering
    T_s = 50
    u_s = [zeros(nu_s) for _ in 1:T_s]
    x_s, _, y_s = simulate(mukf_s, u_s)
    sol_s = forward_trajectory(mukf_s, u_s, y_s)

    @test length(sol_s.xt) == T_s
    @test all(length(x) == nxn_s + nxl_s for x in sol_s.xt)

    # Verify covariance is positive definite
    cov_s = LowLevelParticleFilters.covariance(mukf_s)
    @test isposdef(cov_s + cov_s')

    # Verify filtering produces reasonable estimates
    xn_true_s = [x_s[t][1] for t in 1:T_s]
    xn_est_s = [x[1] for x in sol_s.xt]
    @test rmse(xn_true_s, xn_est_s) < 1.5
end

@testset "MUKF with in-place dynamics" begin
    # Create system with regular arrays for in-place operations
    nxn_ip, nxl_ip, ny_ip, nu_ip = 1, 2, 2, 0

    # Out-of-place dynamics returns [dn; dl]
    fn_oop(xn, u, p, t) = [atan.(xn); zeros(nxl_ip)]

    # In-place dynamics returns [dn; dl]
    function fn_ip(xp, xn, u, p, t)
        xp[1:nxn_ip] .= atan.(xn)
        xp[nxn_ip+1:end] .= 0
        xp
    end

    g_ip(xn, u, p, t) = [0.1 * xn[]^2 * sign(xn[]), 0.0]

    An_ip = [1.0 0.0]
    Al_ip = [1.0 0.3; 0.0 0.92]
    A_ip = [An_ip; Al_ip]  # Combined A matrix
    Cl_ip = [0.0 0.0; 1.0 -1.0]
    R1n_ip = [0.01;;]
    R1l_ip = [0.01 0.0; 0.0 0.01]
    R2_ip = [0.1 0.0; 0.0 0.1]

    x0n_ip = zeros(nxn_ip)
    R0n_ip = [1.0;;]
    x0l_ip = zeros(nxl_ip)
    R0l_ip = [0.01 0.0; 0.0 0.01]

    d0n_ip = LowLevelParticleFilters.SimpleMvNormal(x0n_ip, R0n_ip)
    d0l_ip = LowLevelParticleFilters.SimpleMvNormal(x0l_ip, R0l_ip)

    # Unified initial distribution for MUKF
    x0_ip = [x0n_ip; x0l_ip]
    R0_ip = [R0n_ip zeros(nxn_ip, nxl_ip); zeros(nxl_ip, nxn_ip) R0l_ip]
    d0_ip = LowLevelParticleFilters.SimpleMvNormal(x0_ip, R0_ip)

    # Create KF and measurement model
    kf_ip = KalmanFilter(Al_ip, zeros(nxl_ip,nu_ip), Cl_ip, 0, R1l_ip, R2_ip, d0l_ip; ny=ny_ip, nu=nu_ip)
    mm_ip = RBMeasurementModel(g_ip, R2_ip, ny_ip)

    # Create full R1 matrix from blocks
    R1_ip_full = [R1n_ip zeros(nxn_ip, nxl_ip); zeros(nxl_ip, nxn_ip) R1l_ip]

    # Create out-of-place MUKF for reference
    mukf_oop = MUKF{false,false}(dynamics=fn_oop, nl_measurement_model=mm_ip, A=A_ip, Cl=Cl_ip, R1=R1_ip_full, d0=d0_ip, nxn=nxn_ip, nu=nu_ip, ny=ny_ip)

    # Create in-place MUKF
    mukf_ip = MUKF{true,false}(dynamics=fn_ip, nl_measurement_model=mm_ip, A=A_ip, Cl=Cl_ip, R1=R1_ip_full, d0=d0_ip, nxn=nxn_ip, nu=nu_ip, ny=ny_ip)

    # Generate data using out-of-place version
    T_ip = 50
    u_ip = [zeros(nu_ip) for _ in 1:T_ip]
    x_ip, _, y_ip = simulate(mukf_oop, u_ip)

    # Filter with both versions
    sol_oop = forward_trajectory(mukf_oop, u_ip, y_ip)
    sol_ip = forward_trajectory(mukf_ip, u_ip, y_ip)

    # Verify they produce the same results
    @test length(sol_ip.xt) == T_ip
    @test all(length(x) == nxn_ip + nxl_ip for x in sol_ip.xt)

    # Compare state estimates (should be very close)
    @test sol_ip.xt ≈ sol_oop.xt rtol=1e-10

    # Compare log-likelihoods
    @test sol_ip.ll ≈ sol_oop.ll rtol=1e-10

    @test_nowarn simulate(mukf_ip, u_ip[1:10])
end

@testset "MUKF with in-place measurement" begin
    # Test that IPM=true works correctly
    nxn_ipm, nxl_ipm, ny_ipm, nu_ipm = 1, 2, 2, 0

    # Out-of-place versions for comparison - returns [dn; dl]
    fn_oop(xn, u, p, t) = [atan.(xn); zeros(nxl_ipm)]
    g_oop(xn, u, p, t) = [0.1 * xn[]^2 * sign(xn[]), 0.0]

    # In-place measurement function
    function g_ip(y, xn, u, p, t)
        y[1] = 0.1 * xn[]^2 * sign(xn[])
        y[2] = 0.0
        y
    end

    An_ipm = [1.0 0.0]
    Al_ipm = [1.0 0.3; 0.0 0.92]
    A_ipm = [An_ipm; Al_ipm]  # Combined A matrix
    Cl_ipm = [0.0 0.0; 1.0 -1.0]
    R1n_ipm = [0.01;;]
    R1l_ipm = [0.01 0.0; 0.0 0.01]
    R2_ipm = [0.1 0.0; 0.0 0.1]

    x0n_ipm = zeros(nxn_ipm)
    R0n_ipm = [1.0;;]
    x0l_ipm = zeros(nxl_ipm)
    R0l_ipm = [0.01 0.0; 0.0 0.01]

    d0n_ipm = LowLevelParticleFilters.SimpleMvNormal(x0n_ipm, R0n_ipm)
    d0l_ipm = LowLevelParticleFilters.SimpleMvNormal(x0l_ipm, R0l_ipm)

    # Unified initial distribution for MUKF
    x0_ipm = [x0n_ipm; x0l_ipm]
    R0_ipm = [R0n_ipm zeros(nxn_ipm, nxl_ipm); zeros(nxl_ipm, nxn_ipm) R0l_ipm]
    d0_ipm = LowLevelParticleFilters.SimpleMvNormal(x0_ipm, R0_ipm)

    # Create full R1 matrix from blocks
    R1_ipm_full = [R1n_ipm zeros(nxn_ipm, nxl_ipm); zeros(nxl_ipm, nxn_ipm) R1l_ipm]

    # Create out-of-place MUKF for reference
    kf_oop = KalmanFilter(Al_ipm, zeros(nxl_ipm,nu_ipm), Cl_ipm, 0, R1l_ipm, R2_ipm, d0l_ipm; ny=ny_ipm, nu=nu_ipm)
    mm_oop = RBMeasurementModel(g_oop, R2_ipm, ny_ipm)
    mukf_oop = MUKF{false,false}(dynamics=fn_oop, nl_measurement_model=mm_oop, A=A_ipm, Cl=Cl_ipm, R1=R1_ipm_full, d0=d0_ipm, nxn=nxn_ipm, nu=nu_ipm, ny=ny_ipm)

    # Create in-place measurement MUKF
    kf_ipm = KalmanFilter(Al_ipm, zeros(nxl_ipm,nu_ipm), Cl_ipm, 0, R1l_ipm, R2_ipm, d0l_ipm; ny=ny_ipm, nu=nu_ipm)
    mm_ipm = RBMeasurementModel{true}(g_ip, R2_ipm, ny_ipm)
    mukf_ipm = MUKF{false,true}(dynamics=fn_oop, nl_measurement_model=mm_ipm, A=A_ipm, Cl=Cl_ipm, R1=R1_ipm_full, d0=d0_ipm, nxn=nxn_ipm, nu=nu_ipm, ny=ny_ipm)

    # Generate data using out-of-place version
    T_ipm = 50
    u_ipm = [zeros(nu_ipm) for _ in 1:T_ipm]
    x_ipm, _, y_ipm = simulate(mukf_oop, u_ipm)

    # Filter with both versions
    sol_oop = forward_trajectory(mukf_oop, u_ipm, y_ipm)
    sol_ipm = forward_trajectory(mukf_ipm, u_ipm, y_ipm)

    # Verify they produce the same results
    @test length(sol_ipm.xt) == T_ipm
    @test all(length(x) == nxn_ipm + nxl_ipm for x in sol_ipm.xt)

    # Compare state estimates (should be very close)
    @test sol_ipm.xt ≈ sol_oop.xt rtol=1e-10

    # Compare log-likelihoods
    @test sol_ipm.ll ≈ sol_oop.ll rtol=1e-10

    # Verify covariance is positive definite
    cov_ipm = LowLevelParticleFilters.covariance(mukf_ipm)
    @test isposdef(cov_ipm + cov_ipm')
end

@testset "MUKF vs KF on linear system" begin
    # Test MUKF on a purely linear system against the optimal Kalman filter
    # Even though the system is linear, we place part in the "nonlinear" part
    # The MUKF should match the KF solution exactly (up to numerical tolerance)

    # System dimensions
    nxn = 1  # Nonlinear state (but actually linear)
    nxl = 1  # Linear state
    ny = 2
    nu = 0

    # Linear system:
    # x1' = 0.9*x1 + 0.2*x2 + w1
    # x2' = 0.95*x2 + w2
    # y1 = 1.0*x1 + v1
    # y2 = 0.5*x2 + v2

    # MUKF parameters - dynamics returns [dn; dl]
    fn(xn, u, p, t) = SA[0.9 * xn[]; 0.0]  # [dn; dl] where dn is linear, dl=0
    An = SA[0.2;;]                  # Coupling from linear to nonlinear (1x1 matrix)
    Al = SA[0.95;;]                 # Linear dynamics
    A = [An; Al]                    # Combined A matrix

    g(xn, u, p, t) = SA[xn[]; 0]      # Measurement of nonlinear state
    Cl = SA[0.0; 0.5;;]               # Measurement of linear state (2x1)

    R1n = SA[0.01;;]
    R1l = SA[0.01;;]
    R2 = SA[0.1 0.0; 0.0 0.1]

    x0n = SA[0.5]
    R0n = SA[0.1;;]
    x0l = SA[0.3]
    R0l = SA[0.1;;]

    d0n = LowLevelParticleFilters.SimpleMvNormal(x0n, R0n)
    d0l = LowLevelParticleFilters.SimpleMvNormal(x0l, R0l)

    # Unified initial distribution for MUKF
    x0 = SA[x0n[]; x0l[]]
    R0 = SA[R0n[1] 0.0;
           0.0     R0l[1]]
    d0 = LowLevelParticleFilters.SimpleMvNormal(x0, R0)

    # Create full R1 matrix from blocks
    R1_full = SA[R1n[1]  0.0;
               0.0    R1l[1]]

    # Create MUKF
    kf_mukf = KalmanFilter(Al, zeros(nxl, nu), Cl, 0, R1l, R2, d0l; ny=ny, nu=nu)
    mm = RBMeasurementModel(g, R2, ny)
    mukf = MUKF(; dynamics=fn, nl_measurement_model=mm, A, Cl, R1=R1_full, d0, nxn, nu, ny)

    # Create equivalent standard Kalman filter for full system
    A_full = SA[0.9  0.2;
              0.0  0.95]
    C_full = SA[1.0  0.0;
              0.0  0.5]
    x0_full = SA[x0n[]; x0l[]]
    R0_full = SA[R0n[1] 0.0;
               0.0        R0l[1]]

    d0_full = LowLevelParticleFilters.SimpleMvNormal(x0_full, R0_full)
    kf_full = KalmanFilter(A_full, zeros(2, nu), C_full, 0, R1_full, R2, d0_full; ny=ny, nu=nu)

    @test kf_full.x ≈ mukf.x atol=1e-8
    @test kf_full.R ≈ LowLevelParticleFilters.covariance(mukf) atol=1e-8

    # Generate data from the full KF
    T = 100
    u = [zeros(nu) for _ in 1:T]
    x_true, _, y = simulate(kf_full, u)
    y = SVector.(y)
    u = SVector{0}.(u)

    predict!(kf_full, u[1], y[1])
    predict!(mukf, u[1], y[1])

    @test kf_full.x ≈ mukf.x atol=1e-8
    @test kf_full.R ≈ LowLevelParticleFilters.covariance(mukf) atol=1e-8
    
    llkf, ekf = correct!(kf_full, u[1], y[1])
    llmukf, emukf = correct!(mukf, u[1], y[1])
    
    @test kf_full.x ≈ mukf.x atol=1e-8
    @test kf_full.R ≈ LowLevelParticleFilters.covariance(mukf) atol=1e-8
    @test ekf ≈ emukf atol=1e-8

    # Run both filters
    sol_mukf = forward_trajectory(mukf, u, y)
    a = let u = u, y = y, mukf = mukf
        @allocations forward_trajectory(mukf, u, y)
    end

    @test a <= 19*1.10 # was 19 on julia v1.12

    sol_kf = forward_trajectory(kf_full, u, y)

    # Extract states - MUKF stores [xn; xl], KF stores [x1; x2]
    # They should be identical
    @test length(sol_mukf.xt) == T
    @test length(sol_kf.xt) == T

    # Compare state estimates at each time step
    @test sol_mukf.xt ≈ sol_kf.xt atol=1e-6

    # Compare log-likelihoods
    @test sol_mukf.ll ≈ sol_kf.ll atol=1e-6

    # Compare covariances
    cov_mukf = LowLevelParticleFilters.covariance(mukf)
    cov_kf = kf_full.R
    @test cov_mukf ≈ cov_kf atol=1e-6

    # Verify filtering error against true state
    rmse_mukf = sqrt(sum(sum((sol_mukf.xt[t] .- x_true[t]).^2) for t in 1:T) / T)
    rmse_kf = sqrt(sum(sum((sol_kf.xt[t] .- x_true[t]).^2) for t in 1:T) / T)
    @test rmse_mukf ≈ rmse_kf atol=1e-6

    println("MUKF vs KF comparison on linear system:")
    println("  State estimate difference: ", maximum(maximum(abs.(sol_mukf.xt[t] .- sol_kf.xt[t])) for t in 1:T))
    println("  Log-likelihood difference: ", abs(sol_mukf.ll - sol_kf.ll))
    println("  Covariance difference: ", maximum(abs.(cov_mukf .- cov_kf)))
    println("  RMSE MUKF: ", rmse_mukf)
    println("  RMSE KF: ", rmse_kf)
end

@testset "MUKF with arbitrary state ordering" begin
    # Test reversed ordering: [xl; xn] instead of [xn; xl]
    # This verifies that custom n_inds and l_inds work correctly

    # Use the same system as the main test but with reversed state ordering
    nxn_test = 1
    nxl_test = 3
    nx_test = nxn_test + nxl_test
    ny_test = 2
    nu_test = 0

    # Define indices for reversed ordering: [xl; xn]
    n_inds_rev = 4:4
    l_inds_rev = 1:3

    # Dynamics function returns state in reversed order [dl; dn]
    # where dl = 0 for this system (no direct dynamics for linear state)
    fn_rev(xn, u, p, t) = SA[0.0, 0.0, 0.0, atan(xn[1])]  # [dl; dn] with dl=0, dn=atan(xn)
    g_rev(xn, u, p, t) = SA[0.1 * xn[]^2 * sign(xn[]), 0.0]

    # A matrix in reversed order: since state is [xl; xn], A couples xl to the dynamics
    # A = [Al; An] where Al operates on xl for xl dynamics, An operates on xl for xn dynamics
    Al_rev = [1.0  0.3   0.0;
              0.0  0.92 -0.3;
              0.0  0.3   0.92]  # 3x3 for xl dynamics
    An_rev = [1.0 0.0 0.0]      # 1x3 for xn dynamics
    A_rev = [Al_rev; An_rev]    # Stack in order matching state [xl; xn]

    # Cl remains the same (ny x nxl)
    Cl_rev = [0.0 0.0 0.0;
              1.0 -1.0 1.0]

    # Initial distribution in reversed order: [xl; xn]
    x0_rev = [x0l; x0n]  # xl first, then xn
    R0_rev = [R0l zeros(nxl, nxn); zeros(nxn, nxl) R0n]
    d0_rev = LowLevelParticleFilters.SimpleMvNormal(x0_rev, R0_rev)

    # Measurement model
    mm_rev = RBMeasurementModel(g_rev, R2_mat, ny_test)

    # Process noise in reversed order: [xl; xn]
    R1_rev = [R1l_mat zeros(nxl, nxn); zeros(nxn, nxl) R1n_mat]

    # Create MUKF with custom indices (reuse data from main test)
    mukf_rev = MUKF(
        dynamics=fn_rev,
        nl_measurement_model=mm_rev,
        A=A_rev,
        Cl=Cl_rev,
        R1=R1_rev,
        d0=d0_rev,
        nxn=nxn_test,
        nu=nu_test,
        ny=ny_test,
        n_inds=n_inds_rev,
        l_inds=l_inds_rev,
    )

    sol_rev = forward_trajectory(mukf_rev, u_data, y_meas)

    @test sol_rev.ll ≈ sol.ll rtol=1e-10
end

@testset "MUKF dynamics with arbitrary state ordering" begin
    # The full-state dynamics must be returned in the order of the full state also for custom n_inds and l_inds
    fn_rev(xn, u, p, t) = SA[0.0, 0.0, 0.0, atan(xn[1])]
    A_rev = [Al_mat; An_mat]
    mukf_rev = MUKF(dynamics=fn_rev, nl_measurement_model=RBMeasurementModel((xn, u, p, t) -> SA[0.1 * xn[]^2 * sign(xn[]), 0.0], R2_mat, ny),
        A=A_rev, Cl=Cl, R1=[R1l_mat zeros(nxl, nxn); zeros(nxn, nxl) R1n_mat], d0=LowLevelParticleFilters.SimpleMvNormal([x0l; x0n], [R0l zeros(nxl, nxn); zeros(nxn, nxl) R0n]),
        nxn=nxn, nu=nu, ny=ny, n_inds=4:4, l_inds=1:3)
    x = [1.0, 2.0, 3.0, 0.5] # [xl; xn]
    @test LowLevelParticleFilters.dynamics(mukf_rev)(x, Float64[], nothing, 0.0) ≈ fn_rev(x[4:4], nothing, nothing, 0) + A_rev * x[1:3]
    @test LowLevelParticleFilters.multistep_sse(mukf_rev, u_data, y_meas; h=3) ≈ LowLevelParticleFilters.multistep_sse(mukf, u_data, y_meas; h=3)
end

@testset "MUKF with LinearizedDynamics" begin
    # Full-state dynamics that are affine in xl, the linearization is then exact and the filter
    # must reproduce the MUKF with explicit A
    f_full(x, u, p, t) = fn_mukf(x[1:1], u, p, t) + A_mat * x[2:4]
    mukf_ld = MUKF(dynamics=LinearizedDynamics(f_full), nl_measurement_model=mm, Cl=Cl, R1=R1_full, d0=d0, nxn=nxn, nu=nu, ny=ny)
    sol_ld = forward_trajectory(mukf_ld, u_data, y_meas)
    @test sol_ld.ll ≈ sol.ll rtol=1e-10
    @test all(sol_ld.xt .≈ sol.xt)
    @test all(sol_ld.Rt .≈ sol.Rt)
    @test LowLevelParticleFilters.dynamics(mukf_ld)(x0 .+ 1, u_data[1], nothing, 0.0) ≈ LowLevelParticleFilters.dynamics(mukf)(x0 .+ 1, u_data[1], nothing, 0.0)
    @test LowLevelParticleFilters.multistep_sse(mukf_ld, u_data, y_meas; h=3) ≈ LowLevelParticleFilters.multistep_sse(mukf, u_data, y_meas; h=3)
    x_sim, _, y_sim = simulate(mukf_ld, u_data[1:10])
    @test length(x_sim) == 10

    # Static arrays and the reversed ordering [xl; xn]
    f_rev(x, u, p, t) = SA[0.0, 0.0, 0.0, atan(x[4])] + SMatrix{4,3}([Al_mat; An_mat]) * x[SA[1, 2, 3]]
    d0_rev = LowLevelParticleFilters.SimpleMvNormal(SVector{4}([x0l; x0n]), SMatrix{4,4}([R0l zeros(nxl, nxn); zeros(nxn, nxl) R0n]))
    R1_rev = SMatrix{4,4}([R1l_mat zeros(nxl, nxn); zeros(nxn, nxl) R1n_mat])
    mm_rev = RBMeasurementModel((xn, u, p, t) -> SA[0.1 * xn[]^2 * sign(xn[]), 0.0], SMatrix{2,2}(R2_mat), ny)
    mukf_ld_rev = MUKF(dynamics=LinearizedDynamics(f_rev), nl_measurement_model=mm_rev, Cl=SMatrix{2,3}(Cl), R1=R1_rev, d0=d0_rev, nxn=nxn, nu=nu, ny=ny, n_inds=4:4, l_inds=1:3)
    @test mukf_ld_rev.x isa SVector
    @test mukf_ld_rev.predict_cache.G_matrices[1] isa SMatrix{4,3}
    sol_ld_rev = forward_trajectory(mukf_ld_rev, u_data, y_meas)
    @test sol_ld_rev.ll ≈ sol.ll rtol=1e-10
    @test all(sol_ld_rev.xt[k][[4, 1, 2, 3]] ≈ sol.xt[k] for k in eachindex(sol.xt))

    @test_throws ArgumentError MUKF(dynamics=LinearizedDynamics(f_full), nl_measurement_model=mm, A=A_mat, Cl=Cl, R1=R1_full, d0=d0, nxn=nxn, nu=nu, ny=ny)
    @test_throws ArgumentError MUKF(dynamics=fn_mukf, nl_measurement_model=mm, Cl=Cl, R1=R1_full, d0=d0, nxn=nxn, nu=nu, ny=ny)
end

@testset "MUKF with LinearizedDynamics, dynamics not affine in xl" begin
    # Velocity with an unknown quadratic drag coefficient θ in the linear substate, discretized with RK4.
    # The discrete-time dynamics are not affine in θ, and the MUKF must produce estimates close to a UKF
    # using the same dynamics.
    Ts_d = 0.1
    drag(x, u, p, t) = SA[u[1] - x[2] * x[1] * abs(x[1]), 0.0]
    f_rk4 = SeeToDee.Rk4(drag, Ts_d)
    T_d = 400
    u_d = [SA[5sin(0.05k) + 3sin(0.17k)] for k in 1:T_d]
    θ_true = 0.5
    x_d = [SA[0.0, θ_true]]
    for k in 1:T_d-1
        push!(x_d, f_rk4(x_d[end], u_d[k], nothing, 0.0))
    end
    rng = MersenneTwister(1)
    y_d = [SA[x[1] + 0.01randn(rng)] for x in x_d]
    R1_d = SA[1e-6 0; 0 1e-8]
    R2_d = SA[1e-4;;]
    d0_d = LowLevelParticleFilters.SimpleMvNormal(SA[0.0, 0.3], SA[1.0 0; 0 0.1])
    mukf_d = MUKF(dynamics=LinearizedDynamics(f_rk4), nl_measurement_model=RBMeasurementModel((xn, u, p, t) -> SA[xn[1]], R2_d, 1),
        Cl=SA[0.0;;], R1=R1_d, d0=d0_d, nxn=1, nu=1, ny=1, Ts=Ts_d)
    ukf_d = UnscentedKalmanFilter(f_rk4, (x, u, p, t) -> SA[x[1]], R1_d, R2_d, d0_d; ny=1, nu=1, Ts=Ts_d)
    sol_mukf_d = forward_trajectory(mukf_d, u_d, y_d)
    sol_ukf_d = forward_trajectory(ukf_d, u_d, y_d)
    θ_mukf = [x[2] for x in sol_mukf_d.xt]
    θ_ukf = [x[2] for x in sol_ukf_d.xt]
    @test abs(θ_mukf[end] - θ_true) < 0.01
    @test maximum(abs, θ_mukf[T_d÷2:end] - θ_ukf[T_d÷2:end]) < 1e-5
    @test sol_mukf_d.ll ≈ sol_ukf_d.ll rtol=1e-3

    predict_allocations(f, u) = (predict!(f, u); @allocated predict!(f, u))
    @test predict_allocations(mukf_d, u_d[1]) == 0
end

@testset "Assembly of the full state from the substates, $(nameof(vec)) mean and $(nameof(mat)) covariance" for vec in (Vector, SVector{5}), mat in (Matrix, SMatrix{5,5})
    n_inds, l_inds, x = [2, 4], [5, 1, 3], collect(1.0:5.0) # The permutation is not its own inverse
    d0 = LowLevelParticleFilters.SimpleMvNormal(vec(x), mat(1.0I(5)))
    statetype = Ref{Any}()
    function dyn(x, u, p, t)
        eltype(x) === Float64 && (statetype[] = typeof(x))
        x
    end
    mm = RBMeasurementModel((xn, u, p, t) -> xn[SA[1]], SA[1.0;;], 1)
    f = MUKF(; dynamics = LinearizedDynamics(dyn), nl_measurement_model = mm, Cl = zeros(SMatrix{1,3}), R1 = mat(1.0I(5)), d0, nxn = 2, nu = 0, ny = 1, n_inds, l_inds)
    perm = LowLevelParticleFilters.state_permutation(f.n_inds, f.l_inds)
    @test LowLevelParticleFilters.assemble_state(f, f.x, perm, f.xn, f.xl) == x
    predict!(f, SA[0.0])
    @test f.x ≈ x
    @test statetype[] == typeof(f.x) # The dynamics receives the type of the state of the filter
end

@testset "MUKF with a large linear substate" begin
    # The caches contain full-state vectors and matrices of size nx × nxl, static arrays are therefore only used for a
    # small full state dimension, independently of the dimension of the nonlinear substate
    nxn_b, nxl_b = 1, 51
    nx_b = nxn_b + nxl_b
    fn_b(xn, u, p, t) = [atan(xn[1]); zeros(nxl_b)]
    A_b = [fill(0.01, 1, nxl_b); Matrix(0.99I, nxl_b, nxl_b)]
    Cl_b = [zeros(1, nxl_b); fill(1 / nxl_b, 1, nxl_b)]
    mm_b = RBMeasurementModel((xn, u, p, t) -> [0.1 * xn[1]^2 * sign(xn[1]), 0.0], Matrix(0.1I, 2, 2), 2)
    d0_b = LowLevelParticleFilters.SimpleMvNormal(zeros(nx_b), Matrix(1.0I, nx_b, nx_b))
    mukf_b = MUKF(dynamics=fn_b, nl_measurement_model=mm_b, A=A_b, Cl=Cl_b, R1=Matrix(0.01I, nx_b, nx_b), d0=d0_b, nxn=nxn_b, nu=0, ny=2)
    @test !(mukf_b.predict_cache.Y[1] isa StaticArray)
    @test !(mukf_b.predict_cache.G_matrices[1] isa StaticArray)
    u_b = [zeros(0) for _ in 1:20]
    x_b, _, y_b = simulate(mukf_b, u_b)
    sol_b = forward_trajectory(mukf_b, u_b, y_b)
    @test length(sol_b.xt) == 20
    @test isfinite(sol_b.ll)
end

@testset "MUKF analytic covariance terms with state-dependent coupling matrices" begin
    # x⁺ₙ = xₙ, x⁺ₗ = xₙ xₗ, y = xₙ xₗ with xₙ ~ N(0, 1), xₗ ~ N(1, 1) independent.
    # The exact covariance of x⁺ is [1 1; 1 2] and the exact variance of y is 2.
    dynamics(xn, u, p, t) = SA[xn[1], 0.0]
    A(xn, u, p, t) = SA[0.0; xn[1];;]
    g(xn, u, p, t) = SA[0.0]
    Cl(xn, u, p, t) = SA[xn[1];;]

    μ0 = SA[0.0, 1.0]
    Σ0 = SMatrix{2,2}(1.0I)
    R1 = SMatrix{2,2}(1e-8I)
    R2 = SMatrix{1,1}(1e-8I)
    for weight_params in (TrivialParams(), MerweParams(α = 1.0, β = 0.0))
        mukf = MUKF(; dynamics, nl_measurement_model = RBMeasurementModel(g, R2, 1), A, Cl, R1,
            d0 = LowLevelParticleFilters.SimpleMvNormal(μ0, Σ0), nxn = 1, nu = 0, ny = 1, weight_params)
        ret = correct!(deepcopy(mukf), SA{Float64}[], SA[0.0])
        @test ret.S ≈ SA[2.0;;] atol = 1e-6
        predict!(mukf, SA{Float64}[])
        @test covariance(mukf) ≈ SA[1.0 1.0; 1.0 2.0] atol = 1e-6
    end
end

@testset "MUKF with A independent of xn" begin
    # The products with A are evaluated once per time step when A does not depend on xn, the result must be equal
    # to that obtained when the products are evaluated for each sigma point
    nxn_sh, nxl_sh, ny_sh, nu_sh = 2, 3, 2, 1
    nx_sh = nxn_sh + nxl_sh
    rng = Random.Xoshiro(1)
    A0 = 0.3 .* randn(rng, nx_sh, nxl_sh)
    B0 = randn(rng, nx_sh, nxl_sh)
    Cl0 = randn(rng, ny_sh, nxl_sh)
    Σ0 = let M = randn(rng, nx_sh, nx_sh); M * M' + I end # The conditional mean of xl depends on xn
    T_sh = 30
    u_sh = [SVector{nu_sh}(randn(rng, nu_sh)) for _ in 1:T_sh]
    y_sh = [SVector{ny_sh}(randn(rng, ny_sh)) for _ in 1:T_sh]

    d_sh(xn, u, p, t) = SA[sin(xn[1]) + u[1], cos(xn[2]), xn[1] * xn[2], u[1], 0.1 * xn[1]^2]
    d_dyn(xn, u, p, t) = Vector(d_sh(xn, u, p, t))
    d_ip(xp, xn, u, p, t) = (xp .= d_sh(xn, u, p, t))
    g_sh(xn, u, p, t) = SA[xn[1]^2, xn[2]]
    g_dyn(xn, u, p, t) = Vector(g_sh(xn, u, p, t))

    function compare_shared(F, dynamics, g, A, arr; kwargs...)
        common = (; dynamics, nl_measurement_model = RBMeasurementModel(g, arr(0.1I(ny_sh)), ny_sh), A, Cl = arr(Cl0),
            R1 = arr(0.01I(nx_sh)), d0 = LowLevelParticleFilters.SimpleMvNormal(arr(ones(nx_sh)), arr(Σ0)),
            nxn = nxn_sh, nu = nu_sh, ny = ny_sh, p = 0.2, kwargs...)
        reference = F(; common..., shared_A = false)
        shared = F(; common..., shared_A = true)
        sol_ref = forward_trajectory(reference, u_sh, y_sh)
        sol_shared = forward_trajectory(shared, u_sh, y_sh)
        @test sol_shared.ll ≈ sol_ref.ll rtol=1e-9
        @test sol_shared.x ≈ sol_ref.x rtol=1e-9
        @test sol_shared.xt ≈ sol_ref.xt rtol=1e-9
        @test sol_shared.R ≈ sol_ref.R rtol=1e-9
        @test sol_shared.Rt ≈ sol_ref.Rt rtol=1e-9
        @test typeof(shared.x) == typeof(reference.x)
        @test typeof(shared.R) == typeof(reference.R)
        shared
    end

    static(x::AbstractVector) = SVector{length(x)}(x)
    static(x::AbstractMatrix) = SMatrix{size(x)...}(x)
    As, Bs = static(A0), static(B0)
    Afun(xn, u, p, t) = As + p * (u[1] + 0.01t) * Bs
    Afun_dyn(xn, u, p, t) = Matrix(Afun(xn, u, p, t))
    A3 = cat((A0 .+ 0.01k .* B0 for k in 1:T_sh)...; dims = 3)

    function predict_allocations(f, u)
        predict!(f, u)
        @allocated predict!(f, u)
    end

    @testset "$(nameof(typeof(weight_params)))" for weight_params in (TrivialParams(), MerweParams(α = 1.0, β = 2.0), WikiParams(α = 1.0, β = 0.0, κ = 3.0))
        for A in (As, Afun)
            shared = compare_shared(MUKF, d_sh, g_sh, A, static; weight_params)
            @test shared.x isa SVector
            @test shared.R isa SMatrix
            @test predict_allocations(shared, u_sh[1]) == 0
        end
        # Custom state ordering
        compare_shared(MUKF, d_sh, g_sh, As, static; weight_params, n_inds = [2, 4], l_inds = [5, 1, 3])
    end

    @testset "Dynamic arrays" begin
        for A in (A0, Afun_dyn, A3)
            compare_shared(MUKF, d_dyn, g_dyn, A, Array)
            compare_shared(MUKF{true,false}, d_ip, g_dyn, A, Array)
        end
    end

    # A of a type that differs from the types of the state and the covariance
    @test compare_shared(MUKF, d_sh, g_sh, A0, static).x isa SVector

    # Default value of shared_A, and number of evaluations of A
    kwargs = (; dynamics = d_sh, nl_measurement_model = RBMeasurementModel(g_sh, static(0.1I(ny_sh)), ny_sh), Cl = static(Cl0),
        R1 = static(0.01I(nx_sh)), d0 = LowLevelParticleFilters.SimpleMvNormal(static(ones(nx_sh)), static(Σ0)),
        nxn = nxn_sh, nu = nu_sh, ny = ny_sh, p = 0.2)
    @test MUKF(; kwargs..., A = As).shared_A === Val(true)
    @test MUKF(; kwargs..., A = A3).shared_A === Val(true)
    @test MUKF(; kwargs..., A = Afun).shared_A === Val(false)
    counter = Ref(0)
    Acount(xn, u, p, t) = (counter[] += 1; Afun(xn, u, p, t))
    for (shared_A, evaluations) in ((true, 1), (false, 2nxn_sh + 1))
        f = MUKF(; kwargs..., A = Acount, shared_A)
        counter[] = 0
        predict!(f, u_sh[1])
        @test counter[] == evaluations
    end

    # The mean is computed with the element type of the value returned by A, also if the state is of lower precision
    d0_32 = LowLevelParticleFilters.SimpleMvNormal(SA[0f0, 1f8], SMatrix{2,2}(1f0I))
    for shared_A in (true, false)
        f = MUKF(; dynamics = (xn, u, p, t) -> SA[-1e8, 0.0], nl_measurement_model = RBMeasurementModel((xn, u, p, t) -> SA[xn[1]], SA[1f0;;], 1),
            A = (xn, u, p, t) -> SA[u[1]; 0u[1];;], Cl = SA[0f0;;], R1 = SMatrix{2,2}(1f0I), d0 = d0_32, nxn = 1, nu = 1, ny = 1, shared_A)
        predict!(f, SA[1.00000001])
        @test f.x[1] ≈ 1 rtol=1e-5
    end

    f_full(x, u, p, t) = d_sh(x[SA[1, 2]], u, p, t) + As * x[SA[3, 4, 5]]
    @test_throws ArgumentError MUKF(; kwargs..., dynamics = LinearizedDynamics(f_full), shared_A = true)
end

@testset "MUKF with Cl independent of xn" begin
    # The products with Cl are evaluated once per measurement update when Cl does not depend on xn, the result must be
    # equal to that obtained when the products are evaluated for each sigma point
    nxn_sh, nxl_sh, ny_sh, nu_sh = 2, 3, 2, 1
    nx_sh = nxn_sh + nxl_sh
    rng = Random.Xoshiro(1)
    A0 = 0.3 .* randn(rng, nx_sh, nxl_sh)
    C0 = randn(rng, ny_sh, nxl_sh)
    D0 = randn(rng, ny_sh, nxl_sh)
    Σ0 = let M = randn(rng, nx_sh, nx_sh); M * M' + I end # The conditional mean of xl depends on xn
    T_sh = 30
    u_sh = [SVector{nu_sh}(randn(rng, nu_sh)) for _ in 1:T_sh]
    y_sh = [SVector{ny_sh}(randn(rng, ny_sh)) for _ in 1:T_sh]

    d_sh(xn, u, p, t) = SA[sin(xn[1]) + u[1], cos(xn[2]), xn[1] * xn[2], u[1], 0.1 * xn[1]^2]
    d_dyn(xn, u, p, t) = Vector(d_sh(xn, u, p, t))
    g_sh(xn, u, p, t) = SA[xn[1]^2, xn[2]]
    g_dyn(xn, u, p, t) = Vector(g_sh(xn, u, p, t))
    g_ip(y, xn, u, p, t) = (y .= g_sh(xn, u, p, t))
    static(x::AbstractVector) = SVector{length(x)}(x)
    static(x::AbstractMatrix) = SMatrix{size(x)...}(x)

    function mukf_cl(F, dynamics, mm, Cl, arr; kwargs...)
        F(; dynamics, nl_measurement_model = mm, A = arr(A0), Cl, R1 = arr(0.01I(nx_sh)),
            d0 = LowLevelParticleFilters.SimpleMvNormal(arr(ones(nx_sh)), arr(Σ0)),
            nxn = nxn_sh, nu = nu_sh, ny = ny_sh, p = 0.2, kwargs...)
    end

    function compare_shared_cl(args...; kwargs...)
        reference = mukf_cl(args...; shared_Cl = false, kwargs...)
        shared = mukf_cl(args...; shared_Cl = true, kwargs...)
        sol_ref = forward_trajectory(reference, u_sh, y_sh)
        sol_shared = forward_trajectory(shared, u_sh, y_sh)
        @test sol_shared.ll ≈ sol_ref.ll rtol=1e-9
        @test sol_shared.e ≈ sol_ref.e rtol=1e-9
        @test sol_shared.xt ≈ sol_ref.xt rtol=1e-9
        @test sol_shared.Rt ≈ sol_ref.Rt rtol=1e-9
        @test typeof(shared.x) == typeof(reference.x)
        @test typeof(shared.R) == typeof(reference.R)
        shared
    end

    function correct_allocations(f, u, y)
        correct!(f, u, y)
        @allocated correct!(f, u, y)
    end

    Cs, Ds = static(C0), static(D0)
    Cfun(xn, u, p, t) = Cs + p * (u[1] + 0.01t) * Ds
    Cfun_dyn(xn, u, p, t) = Matrix(Cfun(xn, u, p, t))
    C3 = cat((C0 .+ 0.01k .* D0 for k in 1:T_sh)...; dims = 3)
    mm_s = RBMeasurementModel(g_sh, static(0.1I(ny_sh)), ny_sh)
    mm_d = RBMeasurementModel(g_dyn, Matrix(0.1I(ny_sh)), ny_sh)
    mm_ip = RBMeasurementModel{true}(g_ip, Matrix(0.1I(ny_sh)), ny_sh)

    @testset "$(nameof(typeof(weight_params)))" for weight_params in (TrivialParams(), MerweParams(α = 1.0, β = 2.0), WikiParams(α = 1.0, β = 0.0, κ = 3.0))
        for Cl in (Cs, Cfun)
            shared = compare_shared_cl(MUKF, d_sh, mm_s, Cl, static; weight_params)
            @test shared.x isa SVector
            @test shared.R isa SMatrix
            general = mukf_cl(MUKF, d_sh, mm_s, Cl, static; weight_params, shared_Cl = false)
            @test correct_allocations(shared, u_sh[1], y_sh[1]) == 0
            @test correct_allocations(general, u_sh[1], y_sh[1]) == 0
        end
        # Custom state ordering
        reordered = compare_shared_cl(MUKF, d_sh, mm_s, Cs, static; weight_params, n_inds = [2, 4], l_inds = [5, 1, 3])
        @test correct_allocations(reordered, u_sh[1], y_sh[1]) == 0
    end

    @testset "Dynamic arrays" begin
        for Cl in (C0, Cfun_dyn, C3)
            compare_shared_cl(MUKF, d_dyn, mm_d, Cl, Array)
            compare_shared_cl(MUKF{false,true}, d_dyn, mm_ip, Cl, Array)
        end
    end

    # Cl of a type that differs from the types of the state and the covariance
    @test compare_shared_cl(MUKF, d_sh, mm_s, C0, static).x isa SVector

    # Default value of shared_Cl, and number of evaluations of Cl
    @test mukf_cl(MUKF, d_sh, mm_s, Cs, static).shared_Cl === Val(true)
    @test mukf_cl(MUKF, d_sh, mm_s, C3, static).shared_Cl === Val(true)
    @test mukf_cl(MUKF, d_sh, mm_s, Cfun, static).shared_Cl === Val(false)
    counter = Ref(0)
    Ccount(xn, u, p, t) = (counter[] += 1; Cfun(xn, u, p, t))
    for (shared_Cl, evaluations) in ((true, 1), (false, 2nxn_sh + 1))
        f = mukf_cl(MUKF, d_sh, mm_s, Ccount, static; shared_Cl)
        counter[] = 0
        correct!(f, u_sh[1], y_sh[1])
        @test counter[] == evaluations
    end

    # The covariances are computed with the precision of the weights, also if the matrices are of lower precision.
    # Two almost identical measurements with low measurement noise result in an innovation covariance that is not
    # positive definite in Float32
    C32 = SA[1f0; 1.0001f0;;]
    for shared in (true, false)
        f = MUKF(; dynamics = (xn, u, p, t) -> SA[0f0, 0f0], nl_measurement_model = RBMeasurementModel((xn, u, p, t) -> SA[0f0, 0f0], SMatrix{2,2}(1f-9I), 2),
            A = C32, Cl = C32, R1 = SMatrix{2,2}(1f-9I), d0 = LowLevelParticleFilters.SimpleMvNormal(SA[0f0, 0f0], SMatrix{2,2}(1f0I)),
            nxn = 1, nu = 0, ny = 2, shared_A = shared, shared_Cl = shared)
        ret = correct!(f, SA{Float32}[], SA[0f0, 0f0])
        @test eigmin(Symmetric(Matrix(ret.S))) ≈ 1e-9 rtol=1e-2
    end

    # Cl may be shared also when the dynamics is linearized for each sigma point
    f_full(x, u, p, t) = d_sh(x[SA[1, 2]], u, p, t) + static(A0) * x[SA[3, 4, 5]]
    compare_shared_cl(MUKF, LinearizedDynamics(f_full), mm_s, Cs, static; A = nothing)
end
