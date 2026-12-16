using LowLevelParticleFilters, LinearAlgebra, Random, StaticArrays, Test
using LowLevelParticleFilters: wasserstein_worst_case, worst_case_mse, gelbrich_distance, wdr_mmse,
    gelbrich_linear_oracle, kl_inflate, SimpleMvNormal

randpd(rng, n) = (A = randn(rng, n, n); A * A' + 0.1I)

@testset "Robust measurement models" begin
    rng = MersenneTwister(1)

    @testset "Linear subproblem" begin
        for _ in 1:10
            n = rand(rng, 2:5)
            Σ = randpd(rng, n)
            M = [I(1) -randn(rng, 1, n - 1)]
            D = M' * M
            ρ = 0.1 + rand(rng)
            L, γ, q = gelbrich_linear_oracle(D, Σ, ρ)
            @test gelbrich_distance(L, Σ) ≈ ρ rtol = 1e-6
            @test tr(D * L) ≈ q rtol = 1e-8 # the dual bound is attained
            for _ in 1:20 # no random feasible point exceeds the optimum
                Z = randpd(rng, n)
                t = 1.0
                while gelbrich_distance(Σ + t * (Z - Σ), Σ) > ρ
                    t /= 2
                end
                @test tr(D * (Σ + t * (Z - Σ))) <= tr(D * L) + 1e-8
            end
        end
    end

    @testset "Structured subproblem equals the general one" begin
        for (nx, ny) in ((1, 1), (2, 3), (4, 2)), ρ in (0.1, 1.0)
            Σ = randpd(rng, nx + ny)
            K = randn(rng, nx, ny)
            M = [I(nx) -K]
            L, _, q = gelbrich_linear_oracle(M' * M, Σ, ρ)
            ws = LowLevelParticleFilters.WDRWorkspace(Σ, nx)
            ws.Kt = Matrix(K')
            qs = LowLevelParticleFilters.wdr_oracle!(ws, ρ)
            @test ws.L ≈ L rtol = 1e-8
            @test qs ≈ q rtol = 1e-10
            # static arrays
            n = nx + ny
            wss = LowLevelParticleFilters.WDRWorkspace(SMatrix{n, n}(Σ), Val(nx))
            wss.Kt = SMatrix{ny, nx}(K')
            @test LowLevelParticleFilters.wdr_oracle!(wss, ρ) ≈ q rtol = 1e-10
            @test wss.L isa SMatrix{n, n}
            @test wss.L ≈ L rtol = 1e-8
        end
    end

    @testset "Static arrays" begin
        for (nx, ny) in ((1, 1), (2, 1), (3, 2)), ρ in (0.1, 1.0)
            n = nx + ny
            Σ = randpd(rng, n)
            S, info = wasserstein_worst_case(Σ, nx, ρ)
            Ss, infos = wasserstein_worst_case(SMatrix{n, n}(Σ), Val(nx), ρ)
            @test Ss isa SMatrix{n, n}
            @test infos.K isa SMatrix{nx, ny}
            @test Ss ≈ S rtol = 1e-6
            @test infos.iterations == info.iterations
            @test worst_case_mse(infos.K, SMatrix{n, n}(Σ), Val(nx), ρ) ≈ worst_case_mse(info.K, Σ, nx, ρ) rtol = 1e-8
        end
    end

    @testset "Worst-case covariance is a saddle point" begin
        for (nx, ny) in ((1, 1), (2, 1), (3, 2)), ρ in (0.05, 0.5, 2.0)
            Σ = randpd(rng, nx + ny)
            S, info = wasserstein_worst_case(Σ, nx, ρ; tol = 1e-11)
            @test info.converged
            @test gelbrich_distance(S, Σ) <= ρ * (1 + 1e-6)
            # minimax equals maximin, and no perturbed gain has a smaller worst-case error
            @test worst_case_mse(info.K, Σ, nx, ρ) ≈ wdr_mmse(S, nx) rtol = 1e-6
            for _ in 1:10
                Kp = info.K + 0.05randn(rng, size(info.K))
                @test worst_case_mse(Kp, Σ, nx, ρ) >= wdr_mmse(S, nx) * (1 - 1e-7)
            end
        end
        # ill-conditioned center: the optimum inflates the first standard deviation by ρ
        S, info = wasserstein_worst_case(Matrix(Diagonal([1e-32, 1.0])), 1, 1.0)
        @test wdr_mmse(S, 1) ≈ 1 rtol = 1e-6
        @test_throws ArgumentError wasserstein_worst_case(Matrix(Diagonal([0.0, 1.0])), 1, 1.0)
        @test_throws ArgumentError wasserstein_worst_case(Matrix(1.0I, 2, 2), 1, -1.0)
        # the reported gap bounds the suboptimality of the returned covariance
        Σ = randpd(rng, 3)
        S1, info1 = wasserstein_worst_case(Σ, 2, 1.0; maxiter = 1)
        S2, _ = wasserstein_worst_case(Σ, 2, 1.0; tol = 1e-11)
        @test wdr_mmse(S2, 2) - wdr_mmse(S1, 2) <= info1.gap + 1e-9
        Σc = copy(Σ)
        wasserstein_worst_case(Σ, 2, 1.0)
        @test Σ == Σc # input not modified
    end

    @testset "KL inflation" begin
        P = randpd(rng, 3)
        for c in (1e-6, 1e-3, 0.1)
            M = P \ kl_inflate(P, c)
            @test (tr(M) - 3 - logdet(M)) / 2 ≈ c rtol = 1e-6
        end
    end

    A = [0.9802 0.0196; 0 0.9802]
    C = [1.0 -1.0]
    Q = [1.9608 0.0195; 0.0195 1.9605]
    R = fill(1.0, 1, 1)
    kf = KalmanFilter(A, zeros(2, 0), C, zeros(1, 0), Q, R)
    lin = LinearMeasurementModel(C, 0, R)
    robust(mm) = ExtendedKalmanFilter((x, u, p, t) -> A * x, mm, Q; nu = 0, Ajac = A)
    u = [zeros(0) for _ in 1:100]
    Random.seed!(3)
    x, uu, y = simulate(kf, u)
    sol = forward_trajectory(kf, u, y)

    @testset "Filters" begin
        @test_throws ArgumentError WassersteinMeasurementModel(lin, -0.1)
        @test_throws ArgumentError KLMeasurementModel(lin, -0.1)
        @test_throws ArgumentError WassersteinMeasurementModel(LinearMeasurementModel(C, 0, R; R12 = zeros(2, 1)), 0.1)
        @test_throws ArgumentError WassersteinMeasurementModel(CompositeMeasurementModel(lin, lin), 0.1)

        # zero radius reproduces the Kalman filter
        for mm in (WassersteinMeasurementModel(lin, 0.0), KLMeasurementModel(lin, 0.0))
            s = forward_trajectory(robust(mm), u, y)
            @test reduce(hcat, s.xt) ≈ reduce(hcat, sol.xt)
            @test s.ll ≈ sol.ll
        end

        # positive radius: larger posterior covariance, iteration counts recorded
        w = robust(WassersteinMeasurementModel(lin, 0.5))
        sw = forward_trajectory(w, u, y)
        @test tr(sw.Rt[end]) > tr(sol.Rt[end])
        @test isfinite(sw.ll)
        @test length(w.measurement_model.stats) == length(y)

        # nominal-gain variant: same covariance sequence, different estimates
        sn = forward_trajectory(robust(WassersteinMeasurementModel(lin, 0.5; nominal_gain = true)), u, y)
        @test sn.Rt[end] ≈ sw.Rt[end]
        @test !(reduce(hcat, sn.xt) ≈ reduce(hcat, sw.xt))

        # an EKF measurement model with a linear function gives the same result
        emm = EKFMeasurementModel{Float64, false}((x, u, p, t) -> C * x, R; nx = 2, ny = 1)
        se = forward_trajectory(robust(WassersteinMeasurementModel(emm, 0.5)), u, y)
        @test reduce(hcat, se.xt) ≈ reduce(hcat, sw.xt)

        # KL: inflation of the predicted covariance before each correction
        c = 1e-3
        sk = forward_trajectory(robust(KLMeasurementModel(lin, c)), u, y)
        kfr = deepcopy(kf)
        reset!(kfr)
        for k in 1:3
            kfr.R = kl_inflate(kfr.R, c)
            correct!(kfr, u[k], y[k])
            predict!(kfr, u[k])
        end
        @test kfr.x ≈ sk.x[4]

        # direct correction of a KalmanFilter with the model
        kf2 = deepcopy(kf)
        reset!(kf2)
        correct!(kf2, WassersteinMeasurementModel(lin, 0.5), u[1], y[1])
        ekf2 = robust(WassersteinMeasurementModel(lin, 0.5))
        correct!(ekf2, u[1], y[1], LowLevelParticleFilters.parameters(ekf2), 0.0)
        @test kf2.x ≈ ekf2.x
        @test kf2.R ≈ ekf2.R

        # UKF measurement model as inner model, in an unscented Kalman filter
        umm = UKFMeasurementModel{Float64, false, false}((x, u, p, t) -> C * x, R; nx = 2, ny = 1)
        ukf = UnscentedKalmanFilter((x, u, p, t) -> A * x, WassersteinMeasurementModel(umm, 0.5), Q; ny = 1, nu = 0)
        su = forward_trajectory(ukf, u, y)
        @test reduce(hcat, su.xt) ≈ reduce(hcat, sw.xt) rtol = 1e-6

        # static arrays
        As, Cs, Qs, Rs = SMatrix{2, 2}(A), SMatrix{1, 2}(C), SMatrix{2, 2}(Q), SMatrix{1, 1}(R)
        ekfs = ExtendedKalmanFilter((x, u, p, t) -> As * x, WassersteinMeasurementModel(LinearMeasurementModel(Cs, 0, Rs), 0.5), Qs,
            SimpleMvNormal(@SVector(zeros(2)), Qs); nu = 0, Ajac = (x, u, p, t) -> As)
        ss = forward_trajectory(ekfs, u, [SVector{1}(yi) for yi in y])
        @test ss.xt[end] isa SVector{2}
        @test ss.Rt[end] isa SMatrix{2, 2}
        @test reduce(hcat, ss.xt) ≈ reduce(hcat, sw.xt)
        # a static correction allocates only the workspace
        ys = SVector{1}(y[1])
        correct!(deepcopy(ekfs), @SVector(zeros(0)), ys, ekfs.p, 0.0)
        g = deepcopy(ekfs)
        @test (@allocated correct!(g, @SVector(zeros(0)), ys, ekfs.p, 0.0)) < 2000
        klfs = ExtendedKalmanFilter((x, u, p, t) -> As * x, KLMeasurementModel(LinearMeasurementModel(Cs, 0, Rs), 1e-3), Qs,
            SimpleMvNormal(@SVector(zeros(2)), Qs); nu = 0, Ajac = (x, u, p, t) -> As)
        sks = forward_trajectory(klfs, u, [SVector{1}(yi) for yi in y])
        @test sks.Rt[end] isa SMatrix{2, 2}
        @test reduce(hcat, sks.xt) ≈ reduce(hcat, sk.xt) rtol = 1e-8
    end

    @testset "Constant Jacobians as matrices" begin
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

    @testset "Review regressions" begin
        # loss of precision is reported, not certified
        S, info = wasserstein_worst_case([1e12 1e12; 1e12 1e12+1], 1, 0.1)
        @test !(info.converged && info.gap < -1e-8 * wdr_mmse(S, 1))
        # zero radius delegates to the inner model: custom innovation and noiseless measurement
        wrap(y, ŷ) = mod(y[1] - ŷ[1] + π, 2π) .- π
        umm = UKFMeasurementModel{Float64, false, false}((x, u, p, t) -> x, [0.01;;]; nx = 1, ny = 1, innovation = (y, ŷ) -> [wrap(y, ŷ)])
        k1 = KalmanFilter([1.0;;], zeros(1, 0), [1.0;;], zeros(1, 0), [1.0;;], [0.01;;], SimpleMvNormal([π - 0.01], [0.01;;]))
        k2 = deepcopy(k1)
        r1 = correct!(k1, umm, zeros(0), [-π + 0.01])
        r2 = correct!(k2, WassersteinMeasurementModel(umm, 0.0), zeros(0), [-π + 0.01])
        @test r1.e ≈ r2.e && k1.x ≈ k2.x
        k3 = deepcopy(k1)
        r3 = correct!(k3, WassersteinMeasurementModel(umm, 0.01), zeros(0), [-π + 0.01])
        @test abs(r3.e[1]) < 0.1 # the custom innovation is used at positive radius as well
        kn = KalmanFilter([1.0;;], zeros(1, 0), [1.0;;], zeros(1, 0), [1.0;;], [0.0;;])
        @test correct!(kn, WassersteinMeasurementModel(LinearMeasurementModel([1.0;;], 0, [0.0;;]), 0.0), zeros(0), [1.0]).converged
        # square-root filters are rejected before modification
        skf = SqKalmanFilter(A, zeros(2, 0), C, zeros(1, 0), Q, R)
        x0 = copy(skf.x)
        @test_throws ArgumentError correct!(skf, WassersteinMeasurementModel(lin, 0.1), u[1], y[1])
        @test_throws ArgumentError correct!(skf, KLMeasurementModel(lin, 0.1), u[1], y[1])
        @test skf.x == x0
        # the applied gain is returned
        kg = deepcopy(kf); reset!(kg)
        x0 = copy(kg.x)
        rg = correct!(kg, WassersteinMeasurementModel(lin, 0.5; nominal_gain = true), u[1], y[1])
        @test kg.x ≈ x0 + rg.K * rg.e
        @test_throws ArgumentError WassersteinMeasurementModel(lin, 0.5; nominal_gain = true, propagate_worst_case = false)
        @test_throws ArgumentError WassersteinMeasurementModel(lin, 0.5; tol = -1.0)
        @test_throws ArgumentError worst_case_mse(zeros(2, 1), Matrix(1.0I, 3, 3), 2, -0.1)
        # a failed KL correction leaves the covariance unchanged
        kk = deepcopy(kf); reset!(kk)
        P0 = copy(kk.R)
        @test_throws Exception correct!(kk, KLMeasurementModel(lin, 0.1), u[1], y[1], kk.p, 0.0; R2 = [-10.0;;])
        @test kk.R == P0
        # properties of the inner model are forwarded
        @test WassersteinMeasurementModel(lin, 0.1).C == C
    end
end
