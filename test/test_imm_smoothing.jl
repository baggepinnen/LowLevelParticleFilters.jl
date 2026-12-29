using LowLevelParticleFilters
import LowLevelParticleFilters as LLPF
import LowLevelParticleFilters: SimpleMvNormal
using Test, Random, LinearAlgebra, Statistics, StaticArrays

Random.seed!(0)

## Linear jump Markov system with two modes ===================================
const A1s = SA[1.0 0.1; 0 1.0]
const A2s = SA[1.0 0.1; 0 0.6]
const Bs  = SA[0.0; 0.1;;]
const Cs  = SA[1.0 0.0]
const R11s = SA[1e-4 0; 0 1e-3]
const R12s = SA[1e-4 0; 0 0.3]
const R2s  = SA[0.05;;]
const Ptr  = [0.95 0.05; 0.1 0.9]
const μ0   = [0.5, 0.5]
const d0s  = SimpleMvNormal(@SVector(zeros(2)), SMatrix{2,2}(1.0I))

make_kfs() = (KalmanFilter(A1s, Bs, Cs, 0, R11s, R2s, d0s), KalmanFilter(A2s, Bs, Cs, 0, R12s, R2s, d0s))

function simulate_jmls(T, rng, P = (x,u,p,t) -> Ptr)
    s = zeros(Int, T)
    x = Vector{Vector{Float64}}(undef, T)
    y = similar(x)
    u = [randn(rng, 1) for _ in 1:T]
    s[1] = rand(rng) < (P(0,0,0,0)'μ0)[1] ? 1 : 2
    x[1] = Vector(d0s.μ) .+ randn(rng, 2)
    for k in 1:T
        if k > 1
            s[k] = rand(rng) < P(0,0,0,k-2)[s[k-1], 1] ? 1 : 2
            A, R1 = s[k] == 1 ? (A1s, R11s) : (A2s, R12s)
            x[k] = A*x[k-1] + Bs*u[k-1] + cholesky(Matrix(R1)).L*randn(rng, 2)
        end
        y[k] = Cs*x[k] + sqrt(R2s[1])*randn(rng, 1)
    end
    x, u, y, s
end

# Exact posterior means and mode probabilities by enumerating all 2^T mode sequences
function exact_smoother(u, y, P = (x,u,p,t) -> Ptr)
    T = length(y)
    lws = Float64[]
    means = Vector{Vector{Vector{Float64}}}()
    mprobs = Vector{Matrix{Float64}}()
    for bits in 0:(2^T-1)
        s = [((bits >> (k-1)) & 1) + 1 for k in 1:T]
        lw = log((P(0,0,0,0)'μ0)[s[1]]) + sum(log(P(0,0,0,k-2)[s[k-1], s[k]]) for k in 2:T; init=0.0)
        xp = [zeros(2) for _ in 1:T]; Pp = [zeros(2,2) for _ in 1:T]
        xt = similar(xp); Pt = similar(Pp)
        xp[1] = Vector(d0s.μ); Pp[1] = Matrix(d0s.Σ)
        for k in 1:T
            if k > 1
                A, R1 = s[k] == 1 ? (A1s, R11s) : (A2s, R12s)
                xp[k] = A*xt[k-1] + Bs*u[k-1]; Pp[k] = A*Pt[k-1]*A' + R1
            end
            S = Cs*Pp[k]*Cs' + R2s; e = y[k] - Cs*xp[k]; K = Pp[k]*Cs'/S
            lw += -0.5*(dot(e, S\e) + logdet(S))
            xt[k] = xp[k] + K*e; Pt[k] = (I - K*Cs)*Pp[k]
        end
        xs = copy(xt)
        for k in T-1:-1:1
            A = s[k+1] == 1 ? A1s : A2s
            G = Pt[k]*A'/Pp[k+1]
            xs[k] = xt[k] + G*(xs[k+1] - xp[k+1])
        end
        mp = zeros(2, T)
        for k in 1:T
            mp[s[k], k] = 1
        end
        push!(lws, lw); push!(means, xs); push!(mprobs, mp)
    end
    w = exp.(lws .- maximum(lws)); w ./= sum(w)
    sum(w .* means), sum(w .* mprobs)
end

kf1, kf2 = make_kfs()
T = 100
x, u, y, s = simulate_jmls(T, MersenneTwister(1))

@testset "Single model reduces to RTS smoother" begin
    kf = deepcopy(kf1)
    rts = smooth(kf, u, y)
    imm = IMM([deepcopy(kf1)], ones(1,1), [1.0])
    ssol = smooth(imm, u, y)
    @test ssol isa KalmanSmoothingSolution
    @test all(isapprox.(ssol.xT, rts.xT, atol=1e-7))
    @test all(isapprox.(ssol.RT, rts.RT, atol=1e-7))
    @test all(ssol.extraT .≈ 1)

    # Two identical models also reduce to the RTS smoother, the mode probabilities are uninformed
    imm = IMM([deepcopy(kf1), deepcopy(kf1)], Ptr, μ0)
    ssol = smooth(imm, u, y)
    @test all(isapprox.(ssol.xT, rts.xT, atol=1e-7))
    @test all(isapprox.(ssol.RT, rts.RT, atol=1e-7))
    @test ssol.extraT ≈ ssol.extra # Filtered mode probabilities equal the prior here
    prior = Ptr'μ0
    @test ssol.extraT[:, 1] ≈ prior

    # The initialization using the forward filter double counts information at the end of the interval
    ssolf = smooth(imm, u, y; backward_init = :forward)
    @test tr(ssolf.RT[end-1]) < tr(rts.RT[end-1])
    @test_throws ArgumentError smooth(imm, u, y; backward_init = :foo)
end

@testset "Close to exact smoother on short sequences" for P in ((x,u,p,t) -> Ptr, (x,u,p,t) -> isodd(t) ? Ptr : SA[0.2 0.8; 0.7 0.3])
    rng = MersenneTwister(3)
    e_filt = 0.0; e_smooth = 0.0; e_exact = 0.0; d_smooth = 0.0; d_filt = 0.0; m_smooth = 0.0; m_filt = 0.0
    N = 30
    for rep in 1:N
        Ts = 10
        x, u, y, s = simulate_jmls(Ts, rng, P)
        imm = IMM(collect(make_kfs()), P, μ0)
        ssol = smooth(imm, u, y)
        xe, me = exact_smoother(u, y, P)
        @test all(sum(ssol.extraT, dims=1) .≈ 1)
        e_filt   += mean(sum(abs2, ssol.xt[k] - x[k]) for k in 1:Ts)
        e_smooth += mean(sum(abs2, ssol.xT[k] - x[k]) for k in 1:Ts)
        e_exact  += mean(sum(abs2, xe[k] - x[k]) for k in 1:Ts)
        d_filt   += mean(sum(abs2, ssol.xt[k] - xe[k]) for k in 1:Ts)
        d_smooth += mean(sum(abs2, ssol.xT[k] - xe[k]) for k in 1:Ts)
        m_filt   += mean(abs, ssol.extra .- me)
        m_smooth += mean(abs, ssol.extraT .- me)
    end
    @test e_smooth < 0.6e_filt
    @test e_smooth < 1.1e_exact
    @test d_smooth < 0.1d_filt   # The smoothed estimate is much closer to the exact posterior mean than the filtered estimate
    @test m_smooth < 0.2m_filt # The smoothed mode probabilities are closer to the exact ones than the filtered
end

@testset "Mode estimation on a longer sequence" begin
    imm = IMM(collect(make_kfs()), Ptr, μ0)
    ssol = smooth(imm, u, y)
    acc_filt   = mean((ssol.extra[1, :]  .> 0.5) .== (s .== 1))
    acc_smooth = mean((ssol.extraT[1, :] .> 0.5) .== (s .== 1))
    @test acc_smooth >= acc_filt
    rmse(xh) = sqrt(mean(sum(abs2, xh[k] - x[k]) for k in 1:T))
    @test rmse(ssol.xT) < rmse(ssol.xt)
    @test ssol.xT[end] ≈ ssol.xt[end]
    @test ssol.extraT[:, end] ≈ ssol.extra[:, end]

    # Calling smooth on a filtering solution
    sol = forward_trajectory(imm, u, y)
    ssol2 = smooth(sol)
    @test ssol2.xT ≈ ssol.xT
    @test ssol2.extraT ≈ ssol.extraT
    @test ssol2.xt ≈ sol.xt
    @test ssol2.ll ≈ sol.ll
    @test ssol2.extra ≈ sol.extra
end

@testset "Missing measurements" begin
    ym = Vector{Union{Missing, Vector{Float64}}}(copy(y))
    ym[20:25] .= missing
    imm = IMM(collect(make_kfs()), Ptr, μ0)
    ssol = smooth(imm, u, ym)
    @test all(all(isfinite, xi) for xi in ssol.xT)
    @test all(isfinite, ssol.extraT)
    # The smoother bridges the gap, so the uncertainty in the gap is smaller than that of the filter
    @test tr(ssol.RT[23]) < tr(ssol.Rt[23])
end

@testset "No information about the mode without measurements" begin
    # Without measurements, the smoothed mode probabilities equal the prior mode probabilities,
    # independent of the dynamics of the modes and of diffuse_scale
    mk(a) = KalmanFilter(SA[a;;], SA[0.0;;], SA[1.0;;], 0, SA[1.0;;], SA[1.0;;], SimpleMvNormal(SA[0.0], SA[1.0;;]))
    Tm = 4
    ym = Vector{Union{Missing, Vector{Float64}}}(fill(missing, Tm))
    um = [zeros(1) for _ in 1:Tm]
    for Pm in ([1.0 0; 0 1], Ptr), scale in (nothing, 1e4)
        imm = IMM([mk(1.0), mk(0.5)], Pm, μ0)
        ssol = smooth(imm, um, ym; diffuse_scale = scale)
        @test ssol.extraT ≈ ssol.extra rtol = 1e-3
    end
end

@testset "Float32" begin
    fid(x, u, p, t) = x
    d032 = SimpleMvNormal(SA[0f0], SA[1f0;;])
    mk32() = UnscentedKalmanFilter(fid, fid, SA[1f0;;], SA[1f0;;], d032; nu = 0, ny = 1)
    kf64 = KalmanFilter(fill(1.0,1,1), zeros(1,0), fill(1.0,1,1), 0, fill(1.0,1,1), fill(1.0,1,1), SimpleMvNormal(zeros(1), fill(1.0,1,1)))
    rng = MersenneTwister(2)
    for rep in 1:20
        Ts = rand(rng, 2:30)
        y32 = [Float32[randn(rng)] for _ in 1:Ts]
        u32 = [Float32[] for _ in 1:Ts]
        ssol = smooth(IMM([mk32(), mk32()], Float32[0.9 0.1; 0.1 0.9], Float32[0.5, 0.5]), u32, y32)
        ref = smooth(kf64, [Float64[] for _ in 1:Ts], Vector{Float64}.(y32))
        @test all(isapprox(ssol.RT[k][1], ref.RT[k][1], rtol = 1e-3) for k in 1:Ts)
        @test all(isapprox(ssol.xT[k][1], ref.xT[k][1], atol = 1e-3) for k in 1:Ts)
    end
end

@testset "Nonlinear model types" begin
    imm_kf = IMM(collect(make_kfs()), Ptr, μ0)
    ref = smooth(imm_kf, u, y)

    # EKF with linear dynamics should give the same result as the KF
    dyn1(x, u, p, t) = A1s*x + Bs*u
    dyn2(x, u, p, t) = A2s*x + Bs*u
    meas(x, u, p, t) = Cs*x
    ekf1 = ExtendedKalmanFilter(dyn1, meas, R11s, R2s, d0s; nu = 1)
    ekf2 = ExtendedKalmanFilter(dyn2, meas, R12s, R2s, d0s; nu = 1)
    ssol = smooth(IMM([ekf1, ekf2], Ptr, μ0), u, y)
    @test all(isapprox.(ssol.xT, ref.xT, atol=1e-6))
    @test all(isapprox.(ssol.RT, ref.RT, atol=1e-6))
    @test ssol.extraT ≈ ref.extraT atol=1e-6

    # EKF with in-place dynamics
    dyn1!(xp, x, u, p, t) = (xp .= A1s*x + Bs*u)
    dyn2!(xp, x, u, p, t) = (xp .= A2s*x + Bs*u)
    measv(x, u, p, t) = Matrix(Cs)*x
    d0v = SimpleMvNormal(zeros(2), Matrix(1.0I(2)))
    ekf1 = ExtendedKalmanFilter(dyn1!, measv, Matrix(R11s), Matrix(R2s), d0v; nu = 1, ny = 1)
    ekf2 = ExtendedKalmanFilter(dyn2!, measv, Matrix(R12s), Matrix(R2s), d0v; nu = 1, ny = 1)
    @test ekf1 isa ExtendedKalmanFilter{true}
    ssol = smooth(IMM([ekf1, ekf2], Ptr, μ0), u, y)
    @test all(isapprox.(ssol.xT, ref.xT, atol=1e-6))
    @test all(isapprox.(ssol.RT, ref.RT, atol=1e-6))

    # UKF is exact for linear systems
    ukf1 = UnscentedKalmanFilter(dyn1, meas, R11s, R2s, d0s; ny = 1, nu = 1)
    ukf2 = UnscentedKalmanFilter(dyn2, meas, R12s, R2s, d0s; ny = 1, nu = 1)
    ssol = smooth(IMM([ukf1, ukf2], Ptr, μ0), u, y)
    @test all(isapprox.(ssol.xT, ref.xT, atol=1e-6))
    @test all(isapprox.(ssol.RT, ref.RT, atol=1e-6))

    # Nonlinear (invertible) dynamics
    fnl1(x, u, p, t) = SA[x[1] + 0.1*x[2], x[2] - 0.05*sin(x[2])] + Bs*u
    fnl2(x, u, p, t) = SA[x[1] + 0.1*x[2], 0.6*x[2] + 0.1*x[2]^3/(1 + x[2]^2)] + Bs*u
    ekf1 = ExtendedKalmanFilter(fnl1, meas, R11s, R2s, d0s; nu = 1)
    ekf2 = ExtendedKalmanFilter(fnl2, meas, R12s, R2s, d0s; nu = 1)
    ukf1 = UnscentedKalmanFilter(fnl1, meas, R11s, R2s, d0s; ny = 1, nu = 1)
    ukf2 = UnscentedKalmanFilter(fnl2, meas, R12s, R2s, d0s; ny = 1, nu = 1)
    for imm in (IMM([ekf1, ekf2], Ptr, μ0), IMM([ukf1, ukf2], Ptr, μ0))
        ssol = smooth(imm, u, y)
        @test all(all(isfinite, xi) for xi in ssol.xT)
        @test all(isfinite, ssol.extraT)
        @test all(sum(ssol.extraT, dims=1) .≈ 1)
        @test mean(sum(abs2, ssol.xT[k] - x[k]) for k in 1:T) < mean(sum(abs2, ssol.xt[k] - x[k]) for k in 1:T)
    end
end

@testset "Nonlinear dynamics for which few measurements do not determine the state" begin
    # Two masses, cubic spring and friction, position measurement of one mass
    function fc(x, u, fr)
        F = 2(x[1] - x[2]) + 10(x[1] - x[2])^3
        SA[x[3], x[4], -F - 0.1x[3] + u[1], F - 0.1x[4] - fr*tanh(5x[4])]
    end
    function rk4(x, u, fr, h = 0.05)
        k1 = fc(x, u, fr); k2 = fc(x + h/2*k1, u, fr); k3 = fc(x + h/2*k2, u, fr); k4 = fc(x + h*k3, u, fr)
        x + h/6*(k1 + 2k2 + 2k3 + k4)
    end
    R1 = SMatrix{4,4}(Diagonal(SA[1e-8, 1e-8, 2.5e-3, 1e-6])); R2 = SA[1e-3;;]
    d0 = SimpleMvNormal(zero(SVector{4,Float64}), SMatrix{4,4}(0.01I))
    kws = (; nu = 1, ny = 1)
    dyn(fr) = (x, u, p, t) -> rk4(x, u, fr)
    g(x, u, p, t) = SA[x[1]]
    rmse(xh, x) = sqrt(mean(sum(abs2, a - b) for (a, b) in zip(xh, x)))
    u = [SA[5sign(sin(0.05k))] for k in 1:300]
    for seed in 1:5
        rng = MersenneTwister(seed)
        x = accumulate((x, u) -> rk4(x, u, 2.0) + sqrt.(diag(R1)).*randn(rng, SVector{4}), u[1:end-1]; init = d0.μ)
        x = [d0.μ, x...]
        y = [x[1:1] + sqrt(R2)*randn(rng, SVector{1}) for x in x]
        ekf = ExtendedKalmanFilter(dyn(2.0), g, R1, R2, d0; kws...)
        rts = smooth(ekf, u, y)
        ssol = smooth(IMM([ekf], ones(1,1), [1.0]), u, y)
        @test ssol.xT ≈ rts.xT atol = 1e-6
        @test ssol.RT ≈ rts.RT atol = 1e-6
        for F in (ExtendedKalmanFilter, UnscentedKalmanFilter)
            ssol = smooth(IMM([F(dyn(fr), g, R1, R2, d0; kws...) for fr in (2.0, 4.0)], Ptr, μ0), u, y)
            @test rmse(ssol.xT, x) < 0.8rmse(ssol.xt, x)
        end
    end
end

@testset "Linearization of the measurement" begin
    f(x, u, p, t) = SA[x[1] + 0.1x[2], 0.95x[2] - 0.1sin(x[1]) + 0.1u[1]]
    g(x, u, p, t) = SA[x[1] + 0.1x[1]^2]
    R2x(x, u, p, t) = SA[0.05 + 0.1x[1]^2;;]
    R1 = SA[1e-3 0; 0 1e-2]
    u = [SA[sin(0.1k)] for k in 1:100]
    kws = (; nu = 1, ny = 1)
    single(kf, y = y) = smooth(IMM([kf], ones(1,1), [1.0]), u, y)
    ekf = ExtendedKalmanFilter(f, g, R1, R2s, d0s; kws...)
    y = simulate(ekf, u)[3]
    ref = single(ekf)
    # The cross-covariance is a function in order to use the general expressions
    mm = EKFMeasurementModel{Float64,false}(g, R2s; nx = 2, ny = 1, R12 = (x, u, p, t) -> zero(SMatrix{2,1,Float64}))
    @test single(ExtendedKalmanFilter(ekf.kf, f, mm)).xT ≈ ref.xT
    # The filters are equivalent for a linear measurement function and covariance matrix that depends on the state
    h(x, u, p, t) = SA[x[1]]
    ekf = ExtendedKalmanFilter(f, h, R1, R2x, d0s; kws...)
    iekf = IteratedExtendedKalmanFilter(f, h, R1, R2x, d0s; kws...)
    @test single(iekf).xT ≈ single(ekf).xT
end

@testset "Unsupported model types" begin
    sqkf = SqKalmanFilter(A1s, Bs, Cs, 0, R11s, R2s, d0s)
    imm = IMM([sqkf, sqkf], Ptr, μ0)
    @test_throws ArgumentError smooth(imm, u, y)
end
