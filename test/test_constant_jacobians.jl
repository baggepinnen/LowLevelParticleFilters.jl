using LowLevelParticleFilters, LinearAlgebra, Random, Test

@testset "Constant Jacobians as matrices" begin
    A = [0.9802 0.0196; 0 0.9802]
    C = [1.0 -1.0]
    Q = [1.9608 0.0195; 0.0195 1.9605]
    R = fill(1.0, 1, 1)
    kf = KalmanFilter(A, zeros(2, 0), C, zeros(1, 0), Q, R)
    u = [zeros(0) for _ in 1:100]
    Random.seed!(3)
    x, _, y = simulate(kf, u)
    sol = forward_trajectory(kf, u, y)

    ekfm = ExtendedKalmanFilter((x, u, p, t) -> A * x, (x, u, p, t) -> C * x, Q, R; nu = 0, Ajac = A, Cjac = C)
    @test ekfm.Ajac === A
    solm = forward_trajectory(ekfm, u, y)
    @test reduce(hcat, solm.xt) ≈ reduce(hcat, sol.xt)
    @test solm.ll ≈ sol.ll
    smm = smooth(solm, ekfm)
    smk = smooth(sol, kf)
    @test reduce(hcat, smm.xT) ≈ reduce(hcat, smk.xT)
    sqm = SqExtendedKalmanFilter((x, u, p, t) -> A * x, (x, u, p, t) -> C * x, Q, R; nu = 0, Ajac = A, Cjac = C)
    @test reduce(hcat, forward_trajectory(sqm, u, y).xt) ≈ reduce(hcat, sol.xt)
    iekf = IteratedExtendedKalmanFilter((x, u, p, t) -> A * x, (x, u, p, t) -> C * x, Q, R; nu = 0, Ajac = A, Cjac = C)
    @test reduce(hcat, forward_trajectory(iekf, u, y).xt) ≈ reduce(hcat, sol.xt)
    emm = EKFMeasurementModel{Float64, false}((x, u, p, t) -> C * x, R; nx = 2, ny = 1, Cjac = C)
    k1, k2 = deepcopy(kf), deepcopy(kf)
    reset!(k1); reset!(k2)
    correct!(k1, emm, u[1], y[1]); correct!(k2, u[1], y[1])
    @test k1.x ≈ k2.x
end
