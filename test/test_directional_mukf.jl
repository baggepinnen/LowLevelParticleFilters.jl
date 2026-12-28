module DirectionalMUKFTests # Separate namespace, since the file defines constants
using LowLevelParticleFilters
using LowLevelParticleFilters: SimpleMvNormal, multistep_sse, covariance, dynamics
using Test, Random, LinearAlgebra, StaticArrays, Statistics
import Distributions, ForwardDiff
Random.seed!(0)

const Ts = 0.2
eye(n) = SMatrix{n,n}(1.0I)
# The nonlinearity depends on x[1] + k*x[3], where k depends on the input, and on x[2]
direction(u) = 0.5 + 0.1u[1]
d(x, u, p, t) = SA[sin(x[1] + direction(u)*x[3])*(1 + x[2]^2)]
A(x, u, p, t) = SA[0.9 0.1 0.05u[1] 0; 0 0.8 0 0; 0 0 0.95 0; 0.2 0 0 0.9]
const B = SA[0.3; 0.1; 0.0; 0.2;;]
const c = SA[0.1, 0, 0, -0.1]
V(x, u, p, t) = SA[1 0; 0 1; direction(u) 0; 0 0]
pld = PartiallyLinearDynamics(A, B, d, c)
f(x, u, p, t) = A(x, u, p, t)*x + c + B*d(x, u, p, t)
const C = SA[1.0 0 0 0; 0 0 0 1]
const R1 = SMatrix{4,4}(Diagonal(SA[0.01, 0.02, 0.001, 0.01]))
const R2 = 0.05*eye(2)
const R0 = SA[1.0 0.2 0.1 0; 0.2 0.5 0 0; 0.1 0 0.3 0.1; 0 0 0.1 1]
d0 = SimpleMvNormal(SA[0.5, -0.3, 0.2, 0], R0)
mm = LinearMeasurementModel(C, 0, R2)
common = (; R1, d0, nu = 1, Ts)

kf = DirectionalMUKF(; dynamics = f, V, measurement_model = mm, common...)
kfp = DirectionalMUKF(; dynamics = pld, V, measurement_model = mm, common...)
T = 200
u = [SA[randn()] for _ in 1:T]
x, _, y = simulate(kf, u)

same(a, b; tol = 1e-9) = isapprox(a.ll, b.ll; rtol = tol) && isapprox(a.xt, b.xt; rtol = tol) && isapprox(a.R, b.R; rtol = tol)

@testset "PartiallyLinearDynamics" begin
    @test pld(x[3], u[3], nothing, 0) ≈ f(x[3], u[3], nothing, 0)
    @test PartiallyLinearDynamics(eye(4), B, d)(x[3], u[3], nothing, 0) ≈ x[3] + B*d(x[3], u[3], nothing, 0)
    @test same(forward_trajectory(kf, u, y), forward_trajectory(kfp, u, y))
end

@testset "Equivalence with the MUKF in transformed coordinates" begin
    # A constant input results in constant directions
    uc = [SA[0.7] for _ in 1:T]
    Vc = V(d0.μ, uc[1], nothing, 0)
    Q = SMatrix{4,2}(Matrix(qr(Matrix(Vc)).Q))
    N = SMatrix{4,2}(nullspace(Matrix(Vc)'))
    M = [Q N]'
    dz = SimpleMvNormal(M*d0.μ, SMatrix{4,4}(Symmetric(M*R0*M')))
    for weight_params in (TrivialParams(), MerweParams(α = 1.0, β = 0.0, κ = 1.0))
        mukf = MUKF(; dynamics = LinearizedDynamics((z, u, p, t) -> M*f(M'z, u, p, t)), nl_measurement_model = RBMeasurementModel((xn, u, p, t) -> C*Q*xn, R2, 2),
            Cl = C*N, R1 = SMatrix{4,4}(Symmetric(M*R1*M')), d0 = dz, nxn = 2, nu = 1, ny = 2, Ts, weight_params)
        dkf = DirectionalMUKF(; dynamics = f, V = Vc, measurement_model = mm, common..., weight_params)
        # The measurement update of the MUKF is not exact for all choices of weights, only the prediction is compared
        predict!(mukf, uc[1])
        predict!(dkf, uc[1])
        @test M'mukf.x ≈ dkf.x
        @test M'mukf.R*M ≈ dkf.R
        # The result does not depend on the scaling of the directions
        dkf2 = DirectionalMUKF(; dynamics = f, V = Vc*Diagonal(SA[3.0, 0.2]), measurement_model = mm, common..., weight_params)
        predict!(dkf2, uc[1])
        @test dkf2.x ≈ dkf.x
        @test dkf2.R ≈ dkf.R
    end
end

@testset "Directions spanning the state space, equivalence with the UKF" begin
    for weight_params in (TrivialParams(), MerweParams(α = 1.0, β = 0.0, κ = 1.0))
        ukf = UnscentedKalmanFilter(f, mm, R1, d0; nu = 1, ny = 2, Ts, weight_params)
        for dyn in (f, pld)
            dkf = DirectionalMUKF(; dynamics = dyn, V = eye(4), measurement_model = mm, common..., weight_params)
            @test same(forward_trajectory(ukf, u, y), forward_trajectory(dkf, u, y))
        end
    end
end

@testset "Linear dynamics, equivalence with the KalmanFilter" begin
    Al = A(0, SA[0.5], 0, 0)
    ref = KalmanFilter(Al, @SMatrix(zeros(4, 1)), C, 0, R1, R2, d0; Ts)
    dkf = DirectionalMUKF(; dynamics = (x, u, p, t) -> Al*x, V = SA[1.0; 1; 0; 0;;], measurement_model = mm, common...)
    @test same(forward_trajectory(ref, u, y), forward_trajectory(dkf, u, y))
end

@testset "Measurement models" begin
    g(x, u, p, t) = C*x
    sol = forward_trajectory(kf, u, y)
    for m in (UKFMeasurementModel{Float64,false,false}(g, R2; nx = 4, ny = 2), EKFMeasurementModel{Float64,false}(g, R2; nx = 4, ny = 2))
        dkf = DirectionalMUKF(; dynamics = pld, V, measurement_model = m, common...)
        @test same(sol, forward_trajectory(dkf, u, y))
        @test length(simulate(dkf, u)[3][1]) == 2
    end
end

@testset "DirectionalMeasurementModel" begin
    # Nonlinear in x[1] - x[4] only
    g(x, u, p, t) = SA[(x[1] - x[4])^2 + x[2] + u[1], x[3] - x[2]]
    Vy = SA[1.0; 0; 0; -1;;]
    for weight_params in (TrivialParams(), MerweParams(α = 1.0, β = 0.0, κ = 1.0))
        full = UKFMeasurementModel{Float64,false,false}(g, R2; nx = 4, ny = 2, weight_params)
        dir = DirectionalMeasurementModel(g, R2; ny = 2, V = eye(4), weight_params)
        a, b = deepcopy(kfp), deepcopy(kfp)
        ra, rb = correct!(a, full, u[1], y[1]), correct!(b, dir, u[1], y[1])
        @test ra.ll ≈ rb.ll
        @test ra.K ≈ rb.K
        @test a.x ≈ b.x
        @test a.R ≈ b.R
    end
    # Equivalence with the correction with sigma points in transformed coordinates, computed explicitly
    κ = 2.0 # The spread sqrt(3) results in the exact mean and covariance of a quadratic function
    exact = MerweParams(; α = 1.0, β = 0.0, κ)
    C1 = SA[0.0 1 0 0; 0 -1 1 0]
    for Cjac in (nothing, C1)
        mmd = DirectionalMeasurementModel(g, R2; ny = 2, V = Vy, Cjac, weight_params = exact)
        ŷ, S, Pxy = LowLevelParticleFilters.output_moments(kfp, mmd, u[1], nothing, 0, R2)
        (; x, R) = kfp
        m = Vy[:, 1]'x; q = Vy*SA[1.0 0]; L = C1 + 2m*q' # Moments of a quadratic function of a Gaussian variable
        v = (Vy'R*Vy)[1]
        @test ŷ ≈ g(x, u[1], nothing, 0) + SA[v, 0]
        @test S ≈ L*R*L' + SA[2v^2 0; 0 0] + R2
        @test Pxy ≈ R*L'
        dkf = DirectionalMUKF(; dynamics = pld, V, measurement_model = mmd, common...)
        @test isfinite(loglik(dkf, u, y))
        step!(kf, u, y) = (correct!(kf, u, y); predict!(kf, u); nothing)
        measure(kf, u, y) = (step!(kf, u, y); @allocated step!(kf, u, y))
        @test measure(dkf, u[1], y[1]) == 0
    end
    # Directions given by a function, other filters, and arrays with dynamic size
    mmf = DirectionalMeasurementModel(g, R2; ny = 2, V = (x, u, p, t) -> Vy)
    mmc = DirectionalMeasurementModel(g, R2; ny = 2, V = Vy)
    mmv = DirectionalMeasurementModel((args...) -> Vector(g(args...)), Matrix(R2); ny = 2, V = Matrix(Vy))
    ukf(mm) = UnscentedKalmanFilter(f, mm, R1, d0; nu = 1, ny = 2, Ts)
    ref = forward_trajectory(ukf(mmc), u, y)
    @test same(ref, forward_trajectory(ukf(mmf), u, y))
    dkfv = DirectionalMUKF(; dynamics = (args...) -> Vector(f(args...)), V = (args...) -> Matrix{Float64}(V(args...)), measurement_model = mmv, R1 = Matrix(R1), d0 = SimpleMvNormal(Vector(d0.μ), Matrix(R0)), nu = 1, Ts)
    @test same(forward_trajectory(DirectionalMUKF(; dynamics = f, V, measurement_model = mmc, common...), u, y), forward_trajectory(dkfv, u, Vector.(y)))
    reset!(dkfv)
    @test dkfv.R == R0
    @test all(isfinite, forward_trajectory(ukf(QuantizedMeasurementModel(mmc, 0.1)), u, y).ll)
    sq = SqKalmanFilter(eye(4), SA[0.0; 0; 0; 0;;], zeros(SMatrix{2,4}), 0, R1, R2, d0)
    @test_throws ArgumentError correct!(sq, mmc, u[1], y[1], nothing, 0.0)
    # Consistency of the moments in the presence of rounding errors in the projected Jacobian, and with a negative center weight
    P0 = SMatrix{2,2}(1.0f0I)
    f32(g; kwargs...) = UnscentedKalmanFilter((x, u, p, t) -> x, DirectionalMeasurementModel(g, 0.001f0*SMatrix{2,2}(1.0f0I); ny = 2, kwargs...), P0, SimpleMvNormal(SA[0.0f0, 0.0f0], P0); nu = 0, ny = 2)
    kf32 = f32((x, u, p, t) -> SA[tanh(10000*(x[1] + 2x[2])), 0.0f0]; V = SA[1.0f0; 2.0f0;;])
    correct!(kf32, SVector{0,Float32}(), SA[1.0f0, 0.0f0])
    @test isposdef(Symmetric(Matrix(kf32.R)))
    kf32 = f32((x, u, p, t) -> x[1]^2*SA[1.0f0, 0.7f0]; V = SA[1.0f0; 0.0f0;;], weight_params = MerweParams())
    S = correct!(kf32, SVector{0,Float32}(), SA[1.0f0, 0.7f0]).S
    @test S ≈ 2*SA[1 0.7; 0.7 0.49] + 0.001*I rtol = 1e-3
end

@testset "Arrays with dynamic size" begin
    dkf = DirectionalMUKF(; dynamics = (x, u, p, t) -> Vector(f(x, u, p, t)), V = (args...) -> Matrix{Float64}(V(args...)), measurement_model = LinearMeasurementModel(Matrix(C), 0, Matrix(R2)),
        R1 = Matrix(R1), d0 = SimpleMvNormal(Vector(d0.μ), Matrix(R0)), nu = 1, Ts)
    @test dkf.R isa Matrix
    yv = Vector.(y)
    @test same(forward_trajectory(kf, u, y), forward_trajectory(dkf, u, yv))
    dkfp = DirectionalMUKF(; dynamics = PartiallyLinearDynamics((args...) -> Matrix(A(args...)), Matrix(B), (args...) -> Vector(d(args...)), Vector(c)), V = dkf.V,
        measurement_model = dkf.measurement_model, R1 = dkf.R1, d0 = dkf.d0, nu = 1, Ts)
    @test same(forward_trajectory(kf, u, y), forward_trajectory(dkfp, u, yv))
end

@testset "Covariances given as Diagonal" begin
    dkf = DirectionalMUKF(; dynamics = f, V, measurement_model = mm, R1 = Diagonal(diag(R1)), d0 = SimpleMvNormal(d0.μ, Diagonal(diag(R0))), nu = 1, Ts)
    ref = DirectionalMUKF(; dynamics = f, V, measurement_model = mm, R1, d0 = SimpleMvNormal(d0.μ, SMatrix{4,4}(Diagonal(diag(R0)))), nu = 1, Ts)
    @test same(forward_trajectory(dkf, u, y), forward_trajectory(ref, u, y))
    reset!(dkf)
    @test dkf.R == Diagonal(diag(R0))
end

@testset "Generic interface" begin
    ll = loglik(kf, u, y)
    @test ll ≈ forward_trajectory(kf, u, y).ll
    # Missing measurements
    ym = Vector{Union{Missing, eltype(y)}}(y)
    ym[10:20] .= missing
    @test isfinite(loglik(kf, u, ym))
    # Noise-free data results in negligible prediction errors when the covariance is small
    kf0 = DirectionalMUKF(; dynamics = pld, V, measurement_model = mm, R1 = 1e-10*R1, d0 = SimpleMvNormal(d0.μ, 1e-10*R0), nu = 1, Ts)
    _, _, yn = simulate(kf0, u; dynamics_noise = false, measurement_noise = false)
    @test multistep_sse(kf0, u, yn; h = 3) < 1e-12
    # Gradient of the log-likelihood with respect to the noise covariance
    cost(s) = loglik(DirectionalMUKF(; dynamics = pld, V, measurement_model = mm, R1 = s*R1, d0 = SimpleMvNormal(d0.μ .+ 0s, R0 .+ 0s), nu = 1, Ts), u, y)
    @test ForwardDiff.derivative(cost, 1.0) ≈ (cost(1 + 1e-5) - cost(1 - 1e-5))/2e-5 rtol=1e-4
    # Float32
    @test DirectionalMUKF(; dynamics = pld, V, measurement_model = mm, R1, d0 = SimpleMvNormal(Float32.(d0.μ), Float32.(R0)), nu = 1).x isa SVector{4,Float32}
end

@testset "Rounding errors" begin
    d32 = SimpleMvNormal(SA[0f0, 0f0], SMatrix{2,2,Float32}(I))
    m32 = LinearMeasurementModel(SA[1f0 0f0], 0, SA[1f0;;])
    # The derivative along V is large at the mean, the variance must not become negative
    v = SA[1f0; 4f0;;]
    dkf = DirectionalMUKF(; dynamics = (x, u, p, t) -> SA[tanh(1000*(x[1] + 4x[2])), 0f0*x[1]], V = v, measurement_model = m32, R1 = @SMatrix(zeros(Float32, 2, 2)), d0 = d32, nu = 0)
    predict!(dkf, SA[0f0])
    @test dkf.R[1, 1] ≈ 1 rtol=1e-3
    # A constant function is propagated exactly also with a small spread
    dkf = DirectionalMUKF(; dynamics = (x, u, p, t) -> SA[2.2f0, 1.2f0] .+ 0 .* x, V = v, measurement_model = m32, R1 = @SMatrix(zeros(Float32, 2, 2)), d0 = d32, nu = 0, weight_params = MerweParams())
    predict!(dkf, SA[0f0])
    @test dkf.x == SA[2.2f0, 1.2f0]
    @test iszero(dkf.R)
end

@testset "Online use" begin
    # Explicit measurement model without p and t
    a, b = deepcopy(kf), deepcopy(kf)
    @test correct!(a, mm, u[1], y[1]).ll == correct!(b, u[1], y[1]).ll
    # The initial distribution is not modified by the measurement update of arrays with dynamic size
    m = UKFMeasurementModel{Float64,false,false}((x, u, p, t) -> x[1:1], [1.0;;]; nx = 2, ny = 1)
    dkf = DirectionalMUKF(; dynamics = (x, u, p, t) -> x, V = [1.0; 0;;], measurement_model = m, R1 = [1.0 0; 0 1], d0 = SimpleMvNormal([0.0, 0.0], [1.0 0; 0 1]), nu = 0)
    ll = correct!(dkf, Float64[], [1.0]).ll
    reset!(dkf)
    @test dkf.R == I(2)
    @test correct!(dkf, Float64[], [1.0]).ll == ll
end

@testset "Dynamics with restricted argument types" begin
    ft(x::SVector, u, p, t) = f(x, u, p, t)
    @test DirectionalMUKF(; dynamics = ft, V, measurement_model = mm, common...).dynamics === ft
end

@testset "Allocations" begin
    step!(kf, u, y) = (correct!(kf, u, y); predict!(kf, u); nothing)
    measure(kf, u, y) = (step!(kf, u, y); @allocated step!(kf, u, y))
    @test measure(kf, u[1], y[1]) == 0
    @test measure(kfp, u[1], y[1]) == 0
end

@testset "Type inference" begin
    construct(dynamics, V, measurement_model, R1, d0) = DirectionalMUKF(; dynamics, V, measurement_model, R1, d0, nu = 1)
    @test (@inferred construct(pld, V, mm, R1, d0)) isa DirectionalMUKF
    construct_noise(dynamics, V, measurement_model, R1, d0) = DirectionalMUKF{false,true}(; dynamics, V, measurement_model, R1, d0, nu = 1)
    @test (@inferred construct_noise((x, u, p, t, w) -> f(x, u, p, t) .+ w, eye(5), mm, SA[0.1;;], d0)) isa DirectionalMUKF
    # A PartiallyLinearDynamics is not classified as a function that operates in place
    ekf = ExtendedKalmanFilter(KalmanFilter(eye(4), zeros(SMatrix{4,1}), eye(4), 0, R1, R0, d0), f, PartiallyLinearDynamics(eye(4), B, (x, u, p, t) -> SA[0.0]))
    @test correct!(ekf, u[1], d0.μ + SA[1.0, 0, 0, 0], nothing, 0.0).e ≈ SA[1.0, 0, 0, 0]
end

@testset "Noise as an argument of the dynamics" begin
    # The noise w[1] enters nonlinearly, together with x[1] + k*x[3], and w[2] enters linearly
    dw(x, u, p, t, w) = SA[sin(x[1] + direction(u)*x[3] + 0.5w[1])*(1 + x[2]^2)]
    Bw = SA[0.1 0; 0 0.2; 0 0; 0.3 1.0]
    fw(x, u, p, t, w) = A(x, u, p, t)*x + c + Bw*w + B*dw(x, u, p, t, w)
    pldw = PartiallyLinearDynamics(A, B, dw, c; Bw)
    Vw(x, u, p, t) = SA[1 0; 0 1; direction(u) 0; 0 0; 0.5 0; 0 0]
    Rw = SA[0.1 0.02; 0.02 0.05]
    aug = (; measurement_model = mm, R1 = Rw, d0, nu = 1, Ts)
    full = DirectionalMUKF{false,true}(; dynamics = fw, V = Vw, aug...)
    part = DirectionalMUKF{false,true}(; dynamics = pldw, V = Vw, aug...)
    @test full.nw == 2
    @test full.nx == 4
    @test pldw(x[3], u[3], nothing, 0, SA[0.3, -0.2]) ≈ fw(x[3], u[3], nothing, 0, SA[0.3, -0.2])
    xw, _, yw = simulate(full, u)
    ref = forward_trajectory(full, u, yw)
    @test same(ref, forward_trajectory(part, u, yw))

    # All directions, equivalence with the UKF with augmented dynamics
    ukf = UnscentedKalmanFilter{false,false,true,false}(fw, mm, Rw, d0; nu = 1, ny = 2, Ts)
    @test same(forward_trajectory(ukf, u, yw), forward_trajectory(DirectionalMUKF{false,true}(; dynamics = fw, V = eye(6), aug...), u, yw))

    # Equivalence with a filter with the noise included in the state
    xi = SA[1, 2, 3, 4]; wi = SA[5, 6]; Z = zeros(SMatrix{2,4})
    fz(z, u, p, t) = [fw(z[xi], u, p, t, z[wi]); SA[0.0, 0.0]]
    R1z = [zeros(SMatrix{4,6}); [Z Rw]]
    d0z = SimpleMvNormal([d0.μ; SA[0.0, 0.0]], [[R0 Z']; [Z Rw]])
    state = DirectionalMUKF(; dynamics = fz, V = (z, u, p, t) -> Vw(z, u, p, t), measurement_model = LinearMeasurementModel([C zeros(SMatrix{2,2})], 0, R2), R1 = R1z, d0 = d0z, nu = 1, Ts)
    sol = forward_trajectory(state, u, yw)
    @test sol.ll ≈ ref.ll
    @test [z[xi] for z in sol.xt] ≈ ref.xt
    @test [P[xi, xi] for P in sol.R] ≈ ref.R

    # Noise that enters linearly requires no directions, equivalence with additive noise
    additive = DirectionalMUKF(; dynamics = pld, V, measurement_model = mm, R1 = SMatrix{4,4}(Symmetric(Bw*Rw*Bw')), d0, nu = 1, Ts)
    V0(x, u, p, t) = [V(x, u, p, t); zeros(SMatrix{2,2})]
    d5(x, u, p, t, w) = d(x, u, p, t)
    sol = forward_trajectory(additive, u, y)
    for dynamics in ((x, u, p, t, w) -> f(x, u, p, t) + Bw*w, PartiallyLinearDynamics(A, B, d5, c; Bw), PartiallyLinearDynamics(A, B, d5, c; Bw = (x, u, p, t) -> Bw))
        @test same(sol, forward_trajectory(DirectionalMUKF{false,true}(; dynamics, V = V0, aug...), u, y))
    end
    # Noise that enters through d only
    @test same(forward_trajectory(DirectionalMUKF{false,true}(; dynamics = PartiallyLinearDynamics(A, B, dw, c), V = Vw, aug...), u, yw),
        forward_trajectory(DirectionalMUKF{false,true}(; dynamics = (x, u, p, t, w) -> f(x, u, p, t) - B*d(x, u, p, t) + B*dw(x, u, p, t, w), V = Vw, aug...), u, yw))

    # User-provided Jacobian, covariance given as a function or as Diagonal, arrays with dynamic size
    Ajac(x, u, p, t) = [A(x, u, p, t) Bw] # Valid orthogonally to the directions
    @test same(ref, forward_trajectory(DirectionalMUKF{false,true}(; dynamics = fw, V = Vw, aug..., Ajac), u, yw))
    @test same(ref, forward_trajectory(DirectionalMUKF{false,true}(; dynamics = fw, V = Vw, aug..., R1 = (x, u, p, t) -> Rw, nw = 2), u, yw))
    @test same(forward_trajectory(DirectionalMUKF{false,true}(; dynamics = pldw, V = Vw, aug..., R1 = Diagonal(SA[0.1, 0.2])), u, yw),
        forward_trajectory(DirectionalMUKF{false,true}(; dynamics = fw, V = Vw, aug..., R1 = SA[0.1 0; 0 0.2]), u, yw))
    dynamic = (; aug..., measurement_model = LinearMeasurementModel(Matrix(C), 0, Matrix(R2)), R1 = Matrix(Rw), d0 = SimpleMvNormal(Vector(d0.μ), Matrix(R0)), V = (args...) -> Matrix{Float64}(Vw(args...)))
    @test same(ref, forward_trajectory(DirectionalMUKF{false,true}(; dynamics = (args...) -> Vector(fw(args...)), dynamic...), u, Vector.(yw)))
    @test same(ref, forward_trajectory(DirectionalMUKF{false,true}(; dynamics = PartiallyLinearDynamics((a...) -> Matrix(A(a...)), Matrix(B), (a...) -> Vector(dw(a...)), Vector(c); Bw = Matrix(Bw)), dynamic...), u, Vector.(yw)))

    # Generic interface
    all_directions = DirectionalMUKF{false,true}(; dynamics = fw, V = eye(6), aug...)
    @test multistep_sse(all_directions, u, yw; h = 2) ≈ multistep_sse(ukf, u, yw; h = 2)
    reset!(full)
    @test LowLevelParticleFilters.sample_state(full, x[1], u[1], nothing, 0; noise = false) == fw(x[1], u[1], nothing, 0, SA[0.0, 0.0])
    step!(kf, u, y) = (correct!(kf, u, y); predict!(kf, u); nothing)
    measure(kf, u, y) = (step!(kf, u, y); @allocated step!(kf, u, y))
    @test measure(full, u[1], yw[1]) == 0
    @test measure(part, u[1], yw[1]) == 0

    # The mean of the noise is not shared with the output of a simulation, and time-varying covariances determine the noise dimension
    noise_only = DirectionalMUKF{false,true}(; dynamics = (x, u, p, t, w) -> w, V = [0.0; 1.0;;], measurement_model = LinearMeasurementModel([1.0;;], 0, [1.0;;]), R1 = [1.0;;;], d0 = SimpleMvNormal([0.0], [1.0;;]), nu = 0)
    @test noise_only.nw == 1
    x0, _, _ = simulate(noise_only, [Float64[] for _ in 1:3]; dynamics_noise = false)
    x0[2][1] = 7
    reset!(noise_only)
    @test predict!(noise_only, Float64[]) === nothing
    @test noise_only.x == [0]

    @test_throws ArgumentError DirectionalMUKF(; dynamics = pldw, V, measurement_model = mm, common...) # Bw without augmented dynamics
    @test_throws ArgumentError DirectionalMUKF{false,true}(; dynamics = fw, V = Vw, aug..., R1 = (x, u, p, t) -> Rw) # nw missing
    @test_throws ArgumentError DirectionalMUKF{false,true}(; dynamics = fw, V = eye(4), aug...)
end

@testset "Functions that operate in-place, noise as an argument of the measurement function" begin
    inplace(f) = (y, args...) -> (y .= f(args...); nothing)
    fi!(xp, x, u, p, t) = (xp .= f(x, u, p, t); nothing)
    fw(x, u, p, t, w) = f(x, u, p, t) + SA[0, 0, w[1]*x[1], 0]
    g(x, u, p, t) = SA[(x[1] - x[4])^2 + x[2] + u[1], x[3] - x[2]]
    gi!(y, x, u, p, t) = (y .= g(x, u, p, t); nothing)
    ge(x, u, p, t, e) = g(x, u, p, t) .* (1 .+ e)
    static = (; R1, d0, nu = 1, Ts, V)
    dynamic = (; R1 = Matrix(R1), d0 = SimpleMvNormal(Vector(d0.μ), Matrix(R0)), nu = 1, Ts, V = (args...) -> Matrix{Float64}(V(args...)))
    ukfmm(g, IPM, AUGM) = UKFMeasurementModel{Float64,IPM,AUGM}(g, Matrix(R2); nx = 4, ny = 2)
    ekfmm(g, IPM) = EKFMeasurementModel{Float64,IPM}(g, Matrix(R2); nx = 4, ny = 2)
    dirmm(g) = DirectionalMeasurementModel(g, Matrix(R2); ny = 2, V = eye(4))
    @test LowLevelParticleFilters.isinplace(dirmm(gi!))
    @test DirectionalMUKF(; dynamics = fi!, dynamic..., measurement_model = mm) isa DirectionalMUKF{true,false}
    for (ip, oop) in ((ukfmm(gi!, true, false), ukfmm(g, false, false)), (ekfmm(gi!, true), ekfmm(g, false)), (dirmm(gi!), dirmm(g)), (ukfmm(inplace(ge), true, true), ukfmm(ge, false, true)))
        ref = DirectionalMUKF(; dynamics = f, static..., measurement_model = oop)
        yn = simulate(ref, u)[3]
        sol = forward_trajectory(ref, u, yn)
        for (dynamics, settings, measurement_model) in ((f, static, ip), (fi!, static, oop), (fi!, dynamic, ip))
            kfi = DirectionalMUKF(; dynamics, settings..., measurement_model)
            @test same(sol, forward_trajectory(kfi, u, yn))
            @test multistep_sse(kfi, u, yn; h = 2) ≈ multistep_sse(ref, u, yn; h = 2)
            @test length(simulate(kfi, u)[3][1]) == 2
        end
        # The same measurement update as the UKF
        a, b = deepcopy(ref), UnscentedKalmanFilter(f, oop, R1, d0; nu = 1, ny = 2, Ts)
        reset!(a)
        @test correct!(a, u[1], yn[1]).ll ≈ correct!(b, u[1], yn[1]).ll
    end
    # Augmented dynamics that operate in-place
    aug = (; V = eye(5), measurement_model = mm, R1 = SA[0.1;;], d0, nu = 1, Ts)
    @test same(forward_trajectory(DirectionalMUKF{false,true}(; dynamics = fw, aug...), u, y), forward_trajectory(DirectionalMUKF{true,true}(; dynamics = inplace(fw), aug...), u, y))
end

@testset "BatchedFunction" begin
    col(f) = (X, u, p, t, W...) -> reduce(hcat, [f(X[:, i], u, p, t, map(W -> W[:, i], W)...) for i in axes(X, 2)])
    static(f) = (X, u, p, t, W...) -> hcat(ntuple(i -> f(X[:, i], u, p, t, map(W -> W[:, i], W)...), Val(size(X, 2)))...)
    # The function d in terms of matrices
    db(X, u, p, t) = (sin.(X[1, :] + direction(u)*X[3, :]) .* (1 .+ X[2, :].^2))'
    g(x, u, p, t) = SA[(x[1] - x[4])^2 + x[2] + u[1], x[3] - x[2]]
    gb(X, u, p, t) = [((X[1, :] - X[4, :]).^2 + X[2, :] .+ u[1])'; (X[3, :] - X[2, :])']
    Vy = SA[1.0; 0; 0; -1;;]
    vec_(f) = (args...) -> Vector(f(args...))
    step!(kf, u, y) = (correct!(kf, u, y); predict!(kf, u); nothing)
    measure(kf, u, y) = (step!(kf, u, y); @allocated step!(kf, u, y))
    for weight_params in (TrivialParams(), MerweParams(α = 1.0, β = 0.0, κ = 1.0))
        mmg = DirectionalMeasurementModel(g, R2; ny = 2, V = Vy, weight_params)
        ref = forward_trajectory(DirectionalMUKF(; dynamics = f, V, measurement_model = mmg, common..., weight_params), u, y)
        for dynamics in (BatchedFunction(static(f)), BatchedFunction(static(f), f), PartiallyLinearDynamics(A, B, BatchedFunction(db), c), PartiallyLinearDynamics(A, B, BatchedFunction(db, d), c)),
            measurement in (BatchedFunction(gb), BatchedFunction(gb, g))
            mmb = DirectionalMeasurementModel(measurement, R2; ny = 2, V = Vy, weight_params)
            kfb = DirectionalMUKF(; dynamics, V, measurement_model = mmb, common..., weight_params)
            @test same(ref, forward_trajectory(kfb, u, y))
            @test measure(kfb, u[1], y[1]) == 0
        end
        # Arrays with dynamic size
        dynamic = (; V = (args...) -> Matrix{Float64}(V(args...)), R1 = Matrix(R1), d0 = SimpleMvNormal(Vector(d0.μ), Matrix(R0)), nu = 1, Ts, weight_params,
            measurement_model = DirectionalMeasurementModel(BatchedFunction(Matrix ∘ gb), Matrix(R2); ny = 2, V = Matrix(Vy), weight_params))
        for dynamics in (BatchedFunction(col(vec_(f))), PartiallyLinearDynamics((a...) -> Matrix(A(a...)), Matrix(B), BatchedFunction(db), Vector(c)))
            @test same(ref, forward_trajectory(DirectionalMUKF(; dynamics, dynamic...), u, Vector.(y)))
        end
    end
    # Negative center weight of the covariance
    negative = map((PartiallyLinearDynamics(A, B, d, c), PartiallyLinearDynamics(A, B, BatchedFunction(db), c), BatchedFunction(static(f)))) do dynamics
        kf = DirectionalMUKF(; dynamics, V, measurement_model = mm, common..., weight_params = MerweParams(α = 1.0, β = 0.0, κ = -0.5))
        predict!(kf, u[1])
        kf
    end
    for kf in negative[2:3]
        @test kf.x ≈ negative[1].x
        @test kf.R ≈ negative[1].R
    end
    # The function is evaluated once per time step with all sigma points
    sizes = Tuple{Int,Int}[]
    counted = BatchedFunction((X, u, p, t) -> (push!(sizes, size(X)); static(f)(X, u, p, t)), f)
    predict!(DirectionalMUKF(; dynamics = counted, V, measurement_model = mm, common...), u[1])
    @test sizes == [(4, 5)]
    # A vector-valued function with a single output returned as a row vector, simulation, multi-step prediction and other filters
    kfb = DirectionalMUKF(; dynamics = PartiallyLinearDynamics(A, B, BatchedFunction(db), c), V, measurement_model = mm, common...)
    @test simulate(kfb, u; dynamics_noise = false, measurement_noise = false, sample_initial = false)[1] ≈ simulate(kf, u; dynamics_noise = false, measurement_noise = false, sample_initial = false)[1]
    @test multistep_sse(kfb, u, y; h = 2) ≈ multistep_sse(kf, u, y; h = 2)
    ukf(f, g) = UnscentedKalmanFilter(f, g, R1, R2, d0; nu = 1, ny = 2, Ts)
    @test same(forward_trajectory(ukf(f, g), u, y), forward_trajectory(ukf(BatchedFunction(static(f)), BatchedFunction(gb)), u, y))
    # Noise as an argument
    dw(x, u, p, t, w) = SA[sin(x[1] + direction(u)*x[3] + 0.5w[1])*(1 + x[2]^2)]
    dwb(X, u, p, t, W) = (sin.(X[1, :] + direction(u)*X[3, :] + 0.5W[1, :]) .* (1 .+ X[2, :].^2))'
    Bw = SA[0.1 0; 0 0.2; 0 0; 0.3 1.0]
    fw(x, u, p, t, w) = A(x, u, p, t)*x + c + Bw*w + B*dw(x, u, p, t, w)
    Vw(x, u, p, t) = SA[1 0; 0 1; direction(u) 0; 0 0; 0.5 0; 0 0]
    aug = (; V = Vw, measurement_model = mm, R1 = SA[0.1 0.02; 0.02 0.05], d0, nu = 1, Ts)
    ref = forward_trajectory(DirectionalMUKF{false,true}(; dynamics = fw, aug...), u, y)
    for dynamics in (BatchedFunction(static(fw)), BatchedFunction(static(fw), fw), PartiallyLinearDynamics(A, B, BatchedFunction(dwb), c; Bw))
        kfb = DirectionalMUKF{false,true}(; dynamics, aug...)
        @test same(ref, forward_trajectory(kfb, u, y))
        @test measure(kfb, u[1], y[1]) == 0
    end
    kfb = DirectionalMUKF{false,true}(; dynamics = BatchedFunction(col(vec_(fw))), aug..., V = (a...) -> Matrix{Float64}(Vw(a...)), measurement_model = LinearMeasurementModel(Matrix(C), 0, Matrix(R2)), R1 = Matrix(aug.R1), d0 = SimpleMvNormal(Vector(d0.μ), Matrix(R0)))
    @test same(ref, forward_trajectory(kfb, u, Vector.(y)))

    # Element type Float32, the functions are evaluated with and return Float32
    d32 = SimpleMvNormal(Float32.(d0.μ), Float32.(R0))
    kf32(dynamics) = DirectionalMUKF(; dynamics, V = SMatrix{4,4}(1.0f0I), measurement_model = LinearMeasurementModel(Float32.(C), 0, Float32.(R2)), R1 = Float32.(R1), d0 = d32, nu = 0)
    kfb, kfs = kf32(BatchedFunction((X, u, p, t) -> sin.(X)::SMatrix{4,9,Float32})), kf32((x, u, p, t) -> sin.(x))
    predict!(kfb, SA[0f0]); predict!(kfs, SA[0f0])
    @test kfb.x ≈ kfs.x
    @test kfb.R ≈ kfs.R
    # A center point far from the other points, with weight zero, does not affect the accuracy
    outlier(x) = 1f8*(1 - x^2) + x
    for A1 in (SMatrix{1,1}, Matrix)
        I1 = A1(SA[1f0;;])
        kfb = DirectionalMUKF(; dynamics = BatchedFunction((X, u, p, t) -> outlier.(X)), V = I1, measurement_model = LinearMeasurementModel(I1, 0, I1), R1 = 0*I1, d0 = SimpleMvNormal(0*I1[:, 1], I1), nu = 0, weight_params = MerweParams(α = 1.0, β = 0.0, κ = 0.0))
        predict!(kfb, SA[0f0])
        @test kfb.R ≈ I1
    end
    # Long tuples of sigma points
    n = 16
    kfl(dynamics) = DirectionalMUKF(; dynamics, V = eye(n), measurement_model = LinearMeasurementModel(eye(n), 0, eye(n)), R1 = eye(n), d0 = SimpleMvNormal(zeros(SVector{n}), eye(n)), nu = 0)
    kfb, kfs = kfl(BatchedFunction((X, u, p, t) -> cos.(X))), kfl((x, u, p, t) -> cos.(x))
    predict!(kfb, SA[0.0]); predict!(kfs, SA[0.0])
    @test kfb.x ≈ kfs.x
    @test kfb.R ≈ kfs.R
    # The object is classified as out-of-place also if the method of single has optional or restricted arguments
    single(x::SVector, u, p, t, w = nothing) = f(x, u, p, t)
    @test same(forward_trajectory(ukf(f, g), u, y), forward_trajectory(ukf(BatchedFunction(static(f), single), g), u, y))
    # A function with a single output
    for d1 in (BatchedFunction((X, u, p, t) -> sin.(X[SA[1], :] .+ X[SA[2], :])), BatchedFunction((X, u, p, t) -> sin.(X[1, :] + X[2, :])'))
        kfb, kfs = map((d1, (x, u, p, t) -> SA[sin(x[1] + x[2])])) do d
            DirectionalMUKF(; dynamics = PartiallyLinearDynamics(A, B, d, c), V = SA[1.0; 1; 0; 0;;], measurement_model = mm, common...)
        end
        @test same(forward_trajectory(kfb, u, y), forward_trajectory(kfs, u, y))
        @test measure(kfb, u[1], y[1]) == 0
    end
    # The example of the docstring, the same code for scalars and for one vector per state variable
    function substeps(x, v, u)
        h = 0.01
        for _ in 1:100
            a = @. clamp(u[1] - x - 2v, -1, 1)
            v = @. v + h*a
            x = @. x + h*v
        end
        x, v
    end
    single2(x, u, p, t) = SVector(substeps(x[1], x[2], u))
    batch2(X, u, p, t) = ((x, v) = substeps(X[1, :], X[2, :], u); [x'; v'])
    kf2(dynamics) = DirectionalMUKF(; dynamics, V = SA[1.0 0; 0 1], measurement_model = LinearMeasurementModel(SA[1.0 0], 0, SA[0.01;;]), R1 = SA[0.01 0; 0 0.01], d0 = SimpleMvNormal(SA[0.0, 0.0], SA[1.0 0; 0 1]), nu = 1)
    u2, y2 = [SA[2.0*(-1)^(k÷5)] for k in 1:20], [SA[sin(k/3)] for k in 1:20]
    for dynamics in (BatchedFunction(batch2, single2), BatchedFunction(batch2))
        @test same(forward_trajectory(kf2(single2), u2, y2), forward_trajectory(kf2(dynamics), u2, y2))
    end
    @test_throws DimensionMismatch BatchedFunction((X, u, p, t) -> [X -X])(d0.μ, u[1], nothing, 0)
    @test_throws DimensionMismatch predict!(DirectionalMUKF(; dynamics = BatchedFunction((X, u, p, t) -> X[:, 1], f), V, measurement_model = mm, common...), u[1])
end

@testset "BatchedFunction in the UKF and in particle filters" begin
    step!(kf, u, y) = (correct!(kf, u, y); predict!(kf, u); nothing)
    measure(kf, u, y) = (step!(kf, u, y); @allocated step!(kf, u, y))
    col(f) = (X, u, p, t, W...) -> reduce(hcat, [f(X[:, i], u, p, t, map(W -> W[:, i], W)...) for i in axes(X, 2)])
    static(f) = (X, u, p, t, W...) -> hcat(ntuple(i -> f(X[:, i], u, p, t, map(W -> W[:, i], W)...), Val(size(X, 2)))...)
    sizes = Tuple{Int,Int}[]
    counted(f) = BatchedFunction((X, args...) -> (push!(sizes, size(X)); f(X, args...)))
    g(x, u, p, t) = SA[(x[1] - x[4])^2 + x[2] + u[1], x[3] - x[2]]
    fw(x, u, p, t, w) = f(x, u, p, t) + SA[0, 0, w[1]*x[1], w[2]]
    ge(x, u, p, t, e) = g(x, u, p, t) .* (1 .+ e)
    Rw = SA[0.1 0; 0 0.2]
    ukf(f, g; kwargs...) = UnscentedKalmanFilter{false,false,false,false}(f, g, R1, R2, d0; nu = 1, ny = 2, Ts, kwargs...)
    ukfa(f, g) = UnscentedKalmanFilter{false,false,true,true}(f, g, Rw, R2, d0; nu = 1, ny = 2, Ts)
    for (filter, f, g) in ((ukf, f, g), (ukfa, fw, ge))
        ref = forward_trajectory(filter(f, g), u, y)
        kfb = filter(BatchedFunction(static(f)), BatchedFunction(static(g)))
        @test same(ref, forward_trajectory(kfb, u, y))
        @test measure(kfb, u[1], y[1]) == 0
        empty!(sizes)
        step!(filter(counted(static(f)), counted(static(g))), u[1], y[1])
        @test sizes == fill((4, filter === ukf ? 9 : 13), 2)
    end
    # Arrays with dynamic size
    n = 51
    kfl(f, g) = UnscentedKalmanFilter(f, g, Matrix(1.0I, n, n), Matrix(1.0I, 1, 1), SimpleMvNormal(zeros(n), Matrix(1.0I, n, n)); nu = 0, ny = 1)
    ul, yl = [Float64[] for _ in 1:3], [randn(1) for _ in 1:3]
    @test same(forward_trajectory(kfl((x, u, p, t) -> sin.(x), (x, u, p, t) -> x[1:1].^2), ul, yl), forward_trajectory(kfl(BatchedFunction((X, u, p, t) -> sin.(X)), BatchedFunction((X, u, p, t) -> X[1:1, :].^2)), ul, yl))
    # The gradient with respect to a parameter
    cost(f) = q -> loglik(UnscentedKalmanFilter(f, mm, R1, SimpleMvNormal(d0.μ .+ 0q, R0 .+ 0q); nu = 1, ny = 2, Ts, p = q), u, y)
    fq(x, u, p, t) = p*f(x, u, nothing, t)
    @test ForwardDiff.derivative(cost(BatchedFunction(static(fq))), 1.0) ≈ ForwardDiff.derivative(cost(fq), 1.0)

    # Particle filters
    N = 100
    fv(x, u, p, t) = SVector{4}(f(x, u, p, t))
    df, dg = SimpleMvNormal(zeros(SVector{4}), R1), SimpleMvNormal(zeros(SVector{2}), R2)
    pf(f, g, df) = ParticleFilter(N, f, g, df, dg, d0; rng = Xoshiro(1), nu = 1, ny = 2, Ts)
    fnoise(x, u, p, t, noise = false) = f(x, u, p, t) .+ 0.1*noise
    lg(x, u, y, p, t) = LowLevelParticleFilters.extended_logpdf(dg, y - g(x, u, p, t))
    gnoise(x, u, p, t, noise = false) = g(x, u, p, t)
    apf(f; threads = false) = AdvancedParticleFilter(N, f, gnoise, lg, df, d0; rng = Xoshiro(1), nu = 1, ny = 2, Ts, threads)
    batched(f) = counted(col(f))
    colnoise = counted((X, u, p, t, noise = false) -> reduce(hcat, [fnoise(X[:, i], u, p, t, noise) for i in axes(X, 2)]))
    dist = Distributions.MvNormal(zeros(4), Matrix(R1))
    for (a, b) in ((pf(fv, g, df), pf(batched(fv), batched(g), df)), (pf(fv, g, dist), pf(batched(fv), batched(g), dist)), (apf(fnoise), apf(colnoise)), (apf(fnoise), apf(colnoise; threads = true)),
        (AuxiliaryParticleFilter(pf(fv, g, df)), AuxiliaryParticleFilter(pf(batched(fv), batched(g), df))), (AuxiliaryParticleFilter(apf(fnoise)), AuxiliaryParticleFilter(apf(colnoise))))
        empty!(sizes)
        sa, sb = forward_trajectory(a, u, y), forward_trajectory(b, u, y)
        @test sa.x ≈ sb.x
        @test sa.ll ≈ sb.ll
        @test !isempty(sizes) && all(==((4, N)), sizes)
        @test simulate(b, u)[1] isa AbstractVector
    end
    @test_throws DimensionMismatch predict!(ukf(BatchedFunction((X, u, p, t) -> X[SA[1, 2], :]), g), u[1])
end

@testset "BatchedFunction: numeric types and dimensions" begin
    # The predictions are not converted to the numeric type of the measurement
    id = BatchedFunction((X, u, p, t) -> copy(X))
    pf1(g, dg, x0) = ParticleFilter(10, id, g, SimpleMvNormal(SA[1e-6;;]), dg, SimpleMvNormal(SA[x0], SA[1e-20;;]); rng = Xoshiro(1))
    e1 = SimpleMvNormal(SA[1.0;;])
    single(x, u, p, t) = x
    for y in (SA[Float32(2^24)], SA[2^24])
        lls = [(pf = pf1(g, e1, 2.0^24 + 1); correct!(pf, [], y)[1]) for g in (single, id)]
        @test lls[1] ≈ lls[2] ≈ -log(2π)/2 - 0.5
    end
    @test_throws DimensionMismatch correct!(pf1(BatchedFunction((X, u, p, t) -> [X; X]), e1, 0.0), [], SA[0.0])
    scalar(g) = (pf = pf1(g, Distributions.Normal(), 1.0); correct!(pf, [], 0.5)[1])
    @test scalar(BatchedFunction((X, u, p, t) -> 2X)) ≈ scalar((x, u, p, t) -> 2x[1])
    # The noise is added before the conversion to the numeric type of the particles
    fr(x, u, p, t) = SVector{1,Float64}(x) .+ 1
    propagated(f) = (pf = ParticleFilter(10, f, single, SimpleMvNormal(SA[-2.0^24], SA[1e-20;;]), e1, SimpleMvNormal(SA[2f0^24], SA[0f0;;]); rng = Xoshiro(1)); predict!(pf, []); copy(particles(pf)))
    @test propagated(BatchedFunction((X, u, p, t) -> Float64.(X) .+ 1)) == propagated(fr)

    # An output cache with undefined elements
    xs, ys = [zeros(1) for _ in 1:3], Vector{Vector{Float64}}(undef, 3)
    L = LowLevelParticleFilters
    mmc = UKFMeasurementModel{false,false}(id, [1.0;;], 1, 0, -, L.weighted_mean, L.weighted_cov, L.cross_cov, L.SigmaPointCache(xs, ys))
    kf = UnscentedKalmanFilter(single, mmc, [1.0;;]; nu = 0)
    correct!(kf, [], [1.0])
    @test kf.x ≈ [0.5]
end

@testset "Simulation without noise and with wrapped measurement models" begin
    L = LowLevelParticleFilters
    V1, C1 = SA[1f0; 0f0;;], SA[1f0 0f0]
    kf1(mm) = DirectionalMUKF(; dynamics = (x, u, p, t) -> x, V = V1, measurement_model = mm, R1 = SA[1f0 0; 0 1f0], d0 = SimpleMvNormal(SA[1f0, 2f0], SA[1f0 0; 0 1f0]), nu = 0)
    lin = LinearMeasurementModel(C1, 0, SA[1f0;;])
    ip = DirectionalMeasurementModel((y, x, u, p, t) -> (y[1] = x[1]; nothing), SA[1f0;;]; ny = 1, V = V1)
    aug = UKFMeasurementModel{Float32,false,true}((x, u, p, t, e) -> x[SA[1]] .+ e, SA[1f0;;]; nx = 2, ny = 1)
    for (mm, y) in ((lin, [1]), (ip, [1]), (aug, [1]), (L.CompositeMeasurementModel(ip, lin), [1, 1]), (QuantizedMeasurementModel(aug, 1f0), [1]))
        kf = kf1(mm)
        Random.seed!(1); r = rand(); Random.seed!(1)
        ys = L.sample_measurement(kf, kf.x, Float32[]; noise = false)
        @test rand() == r
        @test ys == y && eltype(ys) == Float32
        @test L.measurement_oop(kf)(kf.x, Float32[], nothing, 0) == y
        @test length(simulate(kf, [Float32[], Float32[]])[3][1]) == length(y)
    end
end

@testset "Order, scaling and orthonormalization of the directions" begin
    V0 = V(d0.μ, SA[0.7], nothing, 0)*SA[1.0 0.5; 0 1.0] # The columns are not orthogonal
    predicted(V) = (kf = DirectionalMUKF(; dynamics = f, V, measurement_model = mm, common...); predict!(kf, SA[0.7]); kf)
    ref = predicted(V0)
    for V in (V0*Diagonal(SA[-3.0, 0.2]), V0*SA[2.0 1.0; 0 0.5], SMatrix{4,2}(Matrix(qr(Matrix(V0)).Q)))
        @test predicted(V).x ≈ ref.x
        @test predicted(V).R ≈ ref.R
    end
    @test !isapprox(predicted(V0[:, SA[2, 1]]).x, ref.x; rtol = 1e-6)
end

@testset "Errors" begin
    @test_throws ArgumentError DirectionalMUKF(; dynamics = pld, V, measurement_model = mm, common..., Ajac = eye(4))
    @test_throws ArgumentError DirectionalMUKF{true,false}(; dynamics = pld, V, measurement_model = mm, common...)
    @test_throws ArgumentError DirectionalMUKF(; dynamics = f, V = eye(3), measurement_model = mm, common...)
    singular = DirectionalMUKF(; dynamics = f, V = SA[1.0 -1; 0 0; 0 0; 0 0], measurement_model = mm, common...)
    @test_throws FilterPosDefException predict!(singular, u[1])
end

end
