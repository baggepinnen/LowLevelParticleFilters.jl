module NonlinearDirectionsTests # Separate namespace, since the file defines constants
using LowLevelParticleFilters, LinearAlgebra, StaticArrays, Statistics, Random, Test
import ForwardDiff, SeeToDee
using LowLevelParticleFilters: SimpleMvNormal

# Chain of three masses with a cubic spring between the first two masses and friction on the last mass
const A = let k = 20.0, c = 0.3, T = [2.0 -1 0; -1 2 -1; 0 -1 1]
    SMatrix{6,6}([zeros(3, 3) I(3); -k*T -c*T])
end
const B = SMatrix{6,2}([0.0 0; 0 0; 0 0; -1 0; 1 0; 0 -1])
const V = SMatrix{6,2}([1.0 0; -1 0; 0 0; 0 0; 0 0; 0 1])
const Bu = SA[0, 0, 0, 0, 0, 1.0]
φ(z) = SA[40z[1]^3, 2tanh(5z[2])]
f(x, u, p, t) = A*x + Bu*u[1] + B*φ(V'x)
const u0 = SA[0.0]
rk4(Ts) = SeeToDee.Rk4(f, Ts)
jacobian(F, x) = Matrix(ForwardDiff.jacobian(x -> F(x, u0, nothing, 0), x))
# Relative variation of the Jacobian outside the span of W
function outside(Js, W)
    J̄ = mean(Js)
    D = reduce(vcat, [J - J̄ for J in Js])
    Q = Matrix(qr(Matrix(W)).Q)
    norm(D - D*Q*Q')/norm(D)
end
# Principal angle between subspaces of equal dimension
distance(U, W) = opnorm((I - Matrix(qr(U).Q)*Matrix(qr(U).Q)')*Matrix(qr(W).Q))

@testset "from continuous-time matrices" begin
    @test nonlinear_directions(A, V, 0.1) ≈ exp(Matrix(A)*0.05)'*V
    @test nonlinear_directions(A, V[:, 1], 0.1) ≈ nonlinear_directions(A, V, 0.1)[:, 1:1]
    rng = Xoshiro(1)
    X = [SVector{6}(0.05*randn(rng, 6)) for _ in 1:100]
    hs = (0.01, 0.005)
    Js = [[jacobian(rk4(h), x) for x in X] for h in hs]
    rate(W) = log2(outside(Js[1], W(hs[1]))/outside(Js[2], W(hs[2])))
    @test rate(h -> V) ≈ 1 atol = 0.2
    @test rate(h -> nonlinear_directions(A, V, h)) ≈ 2 atol = 0.2
    @test rate(h -> nonlinear_directions(A, V, h; order = 2)) ≈ 4 atol = 0.4

    W = nonlinear_directions(A, V, 0.1; order = 2)
    @test size(W) == (6, 4)
    @test W'W ≈ I
    @test size(nonlinear_directions(A, V, 0.1; order = 5)) == (6, 6)
    # Unobservable directions are never included
    Au = [Matrix(A) zeros(6, 2); ones(2, 6) -I(2)]
    W = nonlinear_directions(Au, [V; zeros(2, 2)], 0.1; order = 5)
    @test size(W) == (8, 6)
    @test norm(W[7:8, :]) < 1e-12

    @test_throws DimensionMismatch nonlinear_directions(A, V[1:5, :], 0.1)
    @test_throws ArgumentError nonlinear_directions(A, V, 0.1; order = 0)
    @test_throws ArgumentError nonlinear_directions(A, zeros(6, 0), 0.1; order = 2)
    @test_throws ArgumentError nonlinear_directions(A, [V V], 0.1)
    @test_throws ArgumentError nonlinear_directions(A, zeros(6, 1), 0.1; order = 2)
    for order in 1:2
        W32 = nonlinear_directions(Float32.(A), Float32.(V), 0.1f0; order)
        @test eltype(W32) == Float32
        @test distance(Float64.(W32), nonlinear_directions(A, V, 0.1; order)) < 1e-3
    end
end

const R = SMatrix{6,6}(Diagonal(SA[1e-3, 1e-3, 1e-3, 1e-2, 1e-2, 1e-2])) + 1e-4*ones(SMatrix{6,6})
const xs = [SVector{6}(0.1*randn(Xoshiro(i), 6)) for i in 1:10]
const us = [SA[1.0*(-1)^i] for i in 1:10]

@testset "from sampled Jacobians" begin
    est(F, args...; kwargs...) = estimate_nonlinear_directions(F, args...; rng = Xoshiro(1), kwargs...)

    # Forward Euler preserves the directions
    e = est(SeeToDee.ForwardEuler(f, 0.05), xs, us, R; tol = 1e-10)
    @test size(e.V) == (6, 2)
    @test distance(e.V, Matrix(V)) < 1e-6
    @test e.V'R*e.V ≈ I
    @test issorted(e.λ, rev = true)
    @test e.neglected[end] == 0
    @test e.neglected[1] ≈ sum(e.λ[2:end])/sum(e.λ)

    F = rk4(0.05)
    e = est(F, xs, us, R)
    @test e.neglected[2] < 0.01 && e.λ[end] > 0
    @test size(est(F, xs, us, R; tol = 0).V, 2) == 6
    @test size(est(F, xs, us, R; nxn = 3).V, 2) == 3
    @test est(F, xs, us, fill(R, 10); t = zeros(10)).λ ≈ e.λ
    @test est(F, [view(Vector(x), 1:6) for x in xs], us, Matrix(R)).λ ≈ e.λ
    @test est((xp, x, u, p, t) -> (xp .= F(x, u, p, t); nothing), xs, us, R).λ ≈ e.λ
    # The nonlinear direction depends on time
    h(x, u, p, t) = [x[1] + sin(t == 1 ? x[1] : x[2]), x[2]]
    x2 = [zeros(2), zeros(2)]
    @test abs.(normalize(vec(est(h, x2, us[1:2], I(2); t = [1, 1]).V))) ≈ [1, 0] atol = 1e-6
    @test abs.(normalize(vec(est(h, x2, us[1:2], I(2); t = [2, 2]).V))) ≈ [0, 1] atol = 1e-6
    @test size(est(h, x2, us[1:2], I(2); t = [1, 2]).V, 2) == 2

    # The significance is invariant to a change of coordinates, and the directions are transformed correspondingly
    S = Diagonal(SA[1.0, 10, 0.1, 5, 1, 100])
    Js = [[jacobian(F, x + 0.05*randn(rng, SVector{6})) for _ in 1:50] for (x, rng) in zip(xs, Xoshiro.(1:10))]
    e1 = estimate_nonlinear_directions(Js, R; nxn = 2)
    e2 = estimate_nonlinear_directions([[S*J/S for J in Ji] for Ji in Js], S*R*S; nxn = 2)
    @test e1.λ[1:3] ≈ e2.λ[1:3] rtol = 1e-6
    @test distance(S*e2.V, e1.V) < 1e-6
    @test estimate_nonlinear_directions(Js[1], R).λ ≈ estimate_nonlinear_directions(Js[1:1], R).λ
    @test estimate_nonlinear_directions(Js, R; P = 4I(6)).λ ≈ estimate_nonlinear_directions(Js, R; P = I(6)).λ ./ 4
    @test estimate_nonlinear_directions(Js, R; P = fill(4I(6), 10)).λ ≈ estimate_nonlinear_directions(Js, R; P = 4I(6)).λ

    # Linear dynamics
    e = est((x, u, p, t) -> A*x, xs, us, R)
    @test size(e.V) == (6, 0)
    @test iszero(e.λ) && iszero(e.neglected)
    @test size(est((x, u, p, t) -> A*x, xs, us, R; nxn = 2).V) == (6, 2)

    # Noise input: the noise enters nonlinearly together with x[1]
    g(x, w) = SA[0.9x[1] + 0.1x[2], 0.8x[2] + sin(x[1] + 2w[1])]
    Js = [ForwardDiff.jacobian(z -> g(z[SA[1, 2]], z[SA[3]]), randn(Xoshiro(i), SVector{3})) for i in 1:50]
    e = estimate_nonlinear_directions(Js, Matrix(1.0I, 3, 3); tol = 1e-10)
    @test size(e.V) == (3, 1)
    @test e.V ./ e.V[1] ≈ [1, 0, 2]

    # Variation that is small, but larger than the rounding errors of Float32
    J32 = [Float32[1+1f-4*a 0; 0 1+1f-4*b] for a in (-1, 1) for b in (-1, 1)]
    e = estimate_nonlinear_directions(J32, Matrix(1f0I, 2, 2))
    @test eltype(e.V) == eltype(e.λ) == Float32
    @test e.neglected[1] ≈ 0.5 atol = 0.01
    # The result is not affected by additional state variables without variation, by the order of samples of different
    # types, or by the scaling
    e = estimate_nonlinear_directions([cat(J, Matrix(1f0I, 30, 30); dims = (1, 2)) for J in J32], Matrix(1f0I, 32, 32))
    @test e.neglected[1] ≈ 0.5 atol = 0.01
    Jm = [Matrix(1f0I, 2, 2), Matrix((1 + 1e-8)*I, 2, 2)]
    for J in (Jm, reverse(Jm))
        @test estimate_nonlinear_directions(J, Matrix(1f0I, 2, 2)).neglected[1] ≈ 0.5
    end
    for a in (1f-15, 1f15)
        e = estimate_nonlinear_directions([a*J for J in J32], Matrix(1f0I, 2, 2))
        @test e.neglected[1] ≈ 0.5 atol = 0.01
    end
    @test estimate_nonlinear_directions([1f19*I(2), -1f19*I(2)], Matrix(1f0I, 2, 2); P = Matrix(1f0I, 2, 2)).neglected[1] ≈ 0.5
    # Predicted covariance with a large condition number, and a singular one
    J1 = Float32[1 0; 1 1f-4]
    @test all(isfinite, estimate_nonlinear_directions([J1, -J1], Matrix(1f0I, 2, 2)).λ)
    @test all(isfinite, estimate_nonlinear_directions(repeat([J1, -J1], 250), Matrix(1f0I, 2, 2)).λ)
    @test_throws "singular" estimate_nonlinear_directions([ones(2, 2), -ones(2, 2)], Matrix(1.0I, 2, 2))
    # Fewer rows than state variables
    @test length(estimate_nonlinear_directions([[1.0 0 0], [2.0 0 0]], Matrix(1.0I, 3, 3)).λ) == 3

    @test_throws ArgumentError est(F, xs, us, R; N = 0)
    @test_throws ArgumentError est(F, xs[1:0], us[1:0], R)
    @test_throws ArgumentError estimate_nonlinear_directions([Js, Js], [-Matrix(1.0I, 3, 3), Matrix(3.0I, 3, 3)]; P = I(2))
    @test_throws "symmetric" estimate_nonlinear_directions([[1.0 0; 0 1], [2.0 0; 0 1]], [1.0 0; 4 1])
    @test_throws DimensionMismatch estimate_nonlinear_directions([Js[1], ones(2, 2)], Matrix(1.0I, 3, 3))
    @test_throws ArgumentError estimate_nonlinear_directions(Js[1:1], Matrix(1.0I, 3, 3))
    @test_throws ArgumentError estimate_nonlinear_directions(Js, Matrix(1.0I, 3, 3); nxn = 4)
    @test_throws DimensionMismatch estimate_nonlinear_directions(Js, Matrix(1.0I, 2, 2))
    @test_throws DimensionMismatch est(F, xs, us[1:3], R)
    @test_throws "P" estimate_nonlinear_directions([zeros(2, 2), zeros(2, 2)], Matrix(1.0I, 2, 2)) # Singular predicted covariance
end

@testset "bound on the neglected part" begin
    # g(ξ) = F - affine part; E|g - E[g | first r directions]|^2 is estimated using pairs of samples that differ in the other directions
    F = rk4(0.1)
    x, P = xs[1], Matrix(1.0I, 6, 6)
    e = estimate_nonlinear_directions(F, [x], [u0], R; N = 5000, P, nxn = 6, rng = Xoshiro(1))
    G = R*e.V # x = G ξ, ξ ~ N(0, I)
    rng = Xoshiro(2)
    J̄ = mean(jacobian(F, SVector{6}(x + G*randn(rng, 6))) for _ in 1:5000)
    g(ξ) = F(SVector{6}(x + G*ξ), u0, nothing, 0) - J̄*(G*ξ)
    for r in 1:3
        res = mean(1:20000) do _
            ξ = randn(rng, 6)
            ξ2 = [ξ[1:r]; randn(rng, 6 - r)]
            sum(abs2, g(ξ) - g(ξ2))/2
        end
        bound = sum(e.λ[r+1:end])
        @test bound/10 < res < 1.1bound
    end
end

@testset "in the filter" begin
    Ts = 0.05
    F = rk4(Ts)
    mm = LinearMeasurementModel(SA[1.0 0 0 0 0 0; 0 0 1 0 0 0], 0, SA[1e-3 0; 0 1e-3])
    common = (; dynamics = F, measurement_model = mm, R1 = SMatrix{6,6}(Diagonal(SA[1e-6, 1e-6, 1e-6, 1e-2, 1e-2, 1e-2])), d0 = SimpleMvNormal(zero(SVector{6}), R), nu = 1, Ts)
    u = [SA[6sign(sin(0.7i*Ts))] for i in 1:200]
    ukf = UnscentedKalmanFilter(F, mm, common.R1, common.d0; nu = 1, ny = 2, Ts)
    Random.seed!(1)
    y = simulate(ukf, u)[3]
    sol = forward_trajectory(ukf, u, y)
    inds = 50:10:200
    W = estimate_nonlinear_directions(F, sol.xt[inds], u[inds], sol.Rt[inds]; nxn = 2).V
    for Vi in (nonlinear_directions(A, V, Ts), W)
        s = forward_trajectory(DirectionalMUKF(; V = Vi, common...), u, y)
        @test s.xt ≈ sol.xt rtol = 0.02
        @test s.ll ≈ sol.ll rtol = 1e-3
    end

    # The method for a solution is equal to the method with separate arguments
    inds = 50:10:190
    est(args...; kwargs...) = estimate_nonlinear_directions(args...; rng = Xoshiro(1), kwargs...)
    e = est(sol; inds)
    @test e.λ ≈ est(F, sol.xt[inds], u[inds], sol.Rt[inds]; t = sol.t[inds], P = sol.R[inds .+ 1]).λ
    @test size(est(sol).V, 1) == 6
    @test_throws "last time step" est(sol; inds = 200)
    @test_throws ArgumentError est(sol; inds = 1:0)
    ekf = ExtendedKalmanFilter(F, mm, common.R1, common.d0; nu = 1, Ts)
    sqekf = SqExtendedKalmanFilter(F, (x, u, p, t) -> mm.C*x, common.R1, mm.R2, common.d0; nu = 1, ny = 2, Ts)
    ip!(xp, x, u, p, t) = (xp .= F(x, u, p, t); nothing)
    ekf_ip = ExtendedKalmanFilter(ip!, mm, common.R1, common.d0; nu = 1, Ts)
    e_ekf = est(forward_trajectory(ekf, u, y); inds)
    @test e_ekf.λ ≈ e.λ rtol = 0.05
    @test est(forward_trajectory(sqekf, u, y); inds).λ ≈ e_ekf.λ rtol = 1e-6
    @test est(forward_trajectory(ekf_ip, u, y); inds).λ ≈ e_ekf.λ rtol = 1e-6
    kf = KalmanFilter(exp(Matrix(A)*Ts), zeros(6, 1), Matrix(mm.C), 0, Matrix(common.R1), Matrix(mm.R2), SimpleMvNormal(zeros(6), Matrix(R)); Ts)
    @test_throws "not supported" est(forward_trajectory(kf, u, y); inds)
    @test_throws "affine" DirectionalMUKF(; common..., V = zeros(6, 0))

    # Augmented dynamics, where the noise enters nonlinearly together with x[1]
    g(x, u, p, t, w) = SA[0.9x[1] + 0.1x[2] + 0.1w[1], 0.8x[2] + sin(x[1] + 2w[1])]
    mmg = LinearMeasurementModel(SA[1.0 0], 0, SA[0.1;;])
    d0g = SimpleMvNormal(SA[0.0, 0.0], SA[1.0 0; 0 1])
    ukfa = UnscentedKalmanFilter{false,false,true,false}(g, mmg, SA[0.1;;], d0g; nu = 1, ny = 1)
    dkfa = DirectionalMUKF{false,true}(; dynamics = g, V = SA[1.0; 0; 2;;], measurement_model = mmg, R1 = SA[0.1;;], d0 = d0g, nu = 1)
    ya = [SA[sin(0.1i)] for i in 1:50]
    for filter in (ukfa, dkfa)
        ea = est(forward_trajectory(filter, u[1:50], ya); tol = 1e-10)
        @test size(ea.V) == (3, 1)
        @test ea.V ./ ea.V[1] ≈ [1, 0, 2] atol = 1e-6
    end

    # Covariance after one prediction, compared to Monte Carlo sampling and to a filter with directions that do not enter nonlinearly
    x0 = xs[1]
    R0 = 4R
    L = cholesky(R0).L
    rng = Xoshiro(3)
    Xp = [F(x0 + L*randn(rng, SVector{6}), u0, nothing, 0) for _ in 1:200_000]
    Σ = cov(Xp)
    function covariance_error(V)
        kf = DirectionalMUKF(; common..., V, R1 = 1e-12*SMatrix{6,6}(1.0I), d0 = SimpleMvNormal(x0, R0), weight_params = MerweParams(α = 1.0, β = 0.0, κ = 1.0))
        predict!(kf, u0)
        norm(covariance(kf) - Σ)/norm(Σ)
    end
    W = estimate_nonlinear_directions(F, [x0], [u0], R0; nxn = 2, rng).V
    wrong = nullspace((R0*W)')[:, 1:2]
    for Vi in (nonlinear_directions(A, V, Ts), W)
        @test covariance_error(Vi) < covariance_error(wrong)/3
    end
end
end
