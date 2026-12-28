module DirectionalSeeToDeeTests # Separate namespace, since the file defines constants
using LowLevelParticleFilters, SeeToDee, StaticArrays, LinearAlgebra, Random, Test
using LowLevelParticleFilters: SimpleMvNormal
import ForwardDiff
Random.seed!(0)

# Two masses with a cubic spring and friction. The input and the noise act on the first mass, the noise also on the friction
const Ts = 0.1
const A = SA[0.0 0 1 0; 0 0 0 1; -2 2 -0.1 0; 2 -2 0 -0.1]
const B = SA[0.0 0; 0 0; -1 0; 1 -1]
const V = SA[1.0 0; -1 0; 0 0; 0 1]
const Bw = SA[0.0; 0; 1; 0;;]
const W = SA[0.0 0.3]
φ(z, u, p, t) = SA[5z[1]^3, tanh(3z[2])*(1 + 0.1u[1])]
c(u, p, t) = SA[0, 0, u[1]*cos(t), 0.1]
const mm = LinearMeasurementModel(SA[1.0 0 0 0; 0 1 0 0], 0, SA[0.01 0; 0 0.01])
const d0 = SimpleMvNormal(SA[0.1, 0, 0, 0.2], SMatrix{4,4}(0.1I))
const R1 = SMatrix{4,4}(0.01I)
const u = [SA[sin(0.3k)] for k in 1:50]
const args = (; measurement_model = mm, d0, nu = 1)
same(a, b) = isapprox(a.ll, b.ll) && all(splat(isapprox), zip(a.x, b.x)) && all(splat(isapprox), zip(a.R, b.R))

@testset "$method" for method in (SeeToDee.ExponentialEuler, SeeToDee.StrangSplitting)
    integ = method(φ, A, B, V, Ts; c)
    kf = DirectionalMUKF(; dynamics = integ, R1, args...)
    @test kf.Ts == Ts
    y = simulate(kf, u)[3]
    sol = forward_trajectory(kf, u, y)
    # The same integrator as a function, with a Jacobian and with the directions of the partially linear form
    Vd = SeeToDee.partially_linear_form(integ, u[1], nothing, 0.0).V
    ref = DirectionalMUKF(; dynamics = (x, u, p, t) -> integ(x, u, nothing, t), V = Vd, R1, Ts, args...)
    @test same(sol, forward_trajectory(ref, u, y))
    # Without the optional function c
    nc = method(φ, A, B, V, Ts)
    @test same(forward_trajectory(DirectionalMUKF(; dynamics = nc, R1, args...), u, y), forward_trajectory(DirectionalMUKF(; dynamics = (x, u, p, t) -> nc(x, u, nothing, t), V = Vd, R1, Ts, args...), u, y))
    # Matrices given as functions of the parameters
    fun = method(φ, (u, p, t) -> p*A, B, V, Ts; c)
    @test same(sol, forward_trajectory(DirectionalMUKF(; dynamics = fun, R1, p = 1.0, args...), u, y))
    # Parameters provided at call time
    k2, k2ref = DirectionalMUKF(; dynamics = fun, R1, p = 10.0, args...), DirectionalMUKF(; dynamics = fun, R1, p = 2.0, args...)
    @test same(forward_trajectory(k2, u, y, 2.0), forward_trajectory(k2ref, u, y))
    ll(p) = loglik(DirectionalMUKF(; dynamics = method(φ, A, p*B, V, Ts; c), R1, args..., d0 = SimpleMvNormal(d0.μ*one(p), d0.Σ*one(p))), u, y)
    @test ForwardDiff.derivative(ll, 1.0) ≈ (ll(1 + 1e-5) - ll(1 - 1e-5))/2e-5 rtol = 1e-5

    # Noise input
    Rw = SA[0.1;;]
    for kwargs in ((; Bw), (; W), (; Bw, W))
        integw = method(φ, A, B, V, Ts; c, kwargs...)
        kfw = DirectionalMUKF{false,true}(; dynamics = integw, R1 = Rw, args...)
        F = SeeToDee.partially_linear_form(integw, u[1], nothing, 0.0)
        Vz = [F.V; F.W === nothing ? zero(W) : F.W]
        refw = DirectionalMUKF{false,true}(; dynamics = (x, u, p, t, w) -> integw(x, u, nothing, t, w), V = Vz, R1 = Rw, Ts, args...)
        @test same(forward_trajectory(kfw, u, y), forward_trajectory(refw, u, y))
        @test simulate(kfw, u)[1] isa AbstractVector
        @test_throws ArgumentError DirectionalMUKF(; dynamics = integw, R1, args...)
        @test_throws "dimension" DirectionalMUKF{false,true}(; dynamics = integw, R1, args...)
        step!(kf) = (correct!(kf, u[1], y[1]); predict!(kf, u[1]); nothing)
        measure(kf) = (step!(kf); @allocated step!(kf))
        @test measure(kfw) == measure(kf) == 0
    end

    # Arrays with dynamic size
    φv(z, u, p, t) = Vector(φ(z, u, p, t))
    dyn = method(φv, Matrix(A), Matrix(B), Matrix(V), Ts; c = (u, p, t) -> Vector(c(u, p, t)))
    kfd = DirectionalMUKF(; dynamics = dyn, R1 = Matrix(R1), measurement_model = LinearMeasurementModel(Matrix(mm.C), 0, Matrix(mm.R2)), d0 = SimpleMvNormal(Vector(d0.μ), Matrix(d0.Σ)), nu = 1)
    @test same(sol, forward_trajectory(kfd, Vector.(u), Vector.(y)))

    @test_throws ArgumentError DirectionalMUKF(; dynamics = integ, V, R1, args...)
    @test_throws ArgumentError DirectionalMUKF(; dynamics = integ, Ajac = A, R1, args...)
    @test_throws ArgumentError DirectionalMUKF(; dynamics = integ, Ts = 1.0, R1, args...)
    @test_throws ArgumentError DirectionalMUKF{true,false}(; dynamics = integ, R1, args...)
    @test_throws ArgumentError DirectionalMUKF{false,true}(; dynamics = integ, R1, args...)
end
@test_throws ArgumentError DirectionalMUKF(; dynamics = (x, u, p, t) -> x, R1, args...)

end
