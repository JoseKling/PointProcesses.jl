rng = Random.seed!(63)

@testset "Constructors" begin
    pp1 = PoissonProcess(1.0, Normal())
    pp2 = PoissonProcess(1.0)
    pp3 = PoissonProcess()

    @test ndims(pp1) == 1
    @test pp1 isa PoissonProcess
    @test pp2 isa PoissonProcess
    @test pp3 isa PoissonProcess
    @test pp1.λ == 1.0
    @test pp2.λ == 1.0
    @test pp3.λ == 1.0
    @test pp1.mark_dist == Normal()
    @test pp2.mark_dist == NoMarks()
    @test pp3.mark_dist == NoMarks()
    @test_throws DomainError PoissonProcess(-1.0)
end

pp = PoissonProcess(1.0, Normal())

@testset "Interface" begin
    @test string(pp) == "PoissonProcess(1.0, Normal{Float64})"
    @test DensityKind(pp) == HasDensity()

    h = History([0.1, 0.5], 0, 1, [0.0, 0.0])

    @test ground_intensity(pp, 0, h) == 1.0
    @test mark_distribution(pp, 0.0, h) == Normal()
    @test intensity(pp, 0.5, 0, h) == 1.0 * pdf(Normal(), 0.5)
    @test log_intensity(pp, 0.5, 0, h) == log(1.0) + logpdf(Normal(), 0.5)
    @test integrated_ground_intensity(pp, h, 0.0, 1.0) == 1.0
    @test ground_intensity_bound(pp, 0.0, h) == (1.0, Inf)
    @test logdensityof(pp, h) ≈ 2 * log(pdf(Normal(), 0.0)) - 1.0

    f2(λ) = logdensityof(PoissonProcess(λ, Normal()), h)
    gf = ForwardDiff.derivative(f2, 3.0)
    @test all(gf .< 0)
end

pp0 = PoissonProcess(0.0, Normal())
ppvec = PoissonProcess(1.0, MvNormal(Matrix(I, 2, 2)))

@testset "Simulation" begin
    h1 = simulate(rng, pp, 0.0, 1000.0)
    h2 = simulate_ogata(rng, pp, 0.0, 1000.0)
    h3 = simulate(rng, pp0, 0.0, 1000.0)
    h4 = simulate_ogata(rng, pp0, 0.0, 1000.0)

    @test issorted(event_times(h1))
    @test issorted(event_times(h2))
    @test nb_events(h1) > 0
    @test nb_events(h2) > 0
    @test !has_events(h3)
    @test !has_events(h4)

    # Events must lie inside [tmin, tmax), also for tmin != 0
    h5 = simulate(rng, pp, 5.0, 10.0)
    @test all(5.0 .<= event_times(h5) .< 10.0)
    @test logdensityof(pp, h5) < 0

    # Both the times and the marks must be reproducible from a seeded rng
    h6 = simulate(Xoshiro(1), pp, 0.0, 100.0)
    h7 = simulate(Xoshiro(1), pp, 0.0, 100.0)
    @test event_times(h6) == event_times(h7)
    @test event_marks(h6) == event_marks(h7)

    h8 = simulate_ogata(Xoshiro(1), pp, 0.0, 100.0)
    h9 = simulate_ogata(Xoshiro(1), pp, 0.0, 100.0)
    @test event_times(h8) == event_times(h9)
    @test event_marks(h8) == event_marks(h9)
end

@testset "Fitting" begin
    h1 = simulate(rng, pp, 0.0, 1000.0)
    h2 = simulate_ogata(rng, pp, 0.0, 1000.0)

    pp_est1 = fit(PoissonProcess{Float32,Normal}, [h1, h1])
    pp_est2 = fit(PoissonProcess{Float32,Normal}, [h2, h2])

    λ_error1 = mean(abs, pp_est1.λ - pp.λ)
    λ_error2 = mean(abs, pp_est2.λ - pp.λ)
    μ_error1 = mean(abs, pp_est1.mark_dist.μ - pp.mark_dist.μ)
    σ_error1 = mean(abs, pp_est1.mark_dist.σ - pp.mark_dist.σ)
    μ_error2 = mean(abs, pp_est2.mark_dist.μ - pp.mark_dist.μ)
    σ_error2 = mean(abs, pp_est2.mark_dist.σ - pp.mark_dist.σ)

    @test λ_error1 < 0.1
    @test λ_error2 < 0.1
    @test μ_error1 < 0.1
    @test σ_error1 < 0.1
    @test μ_error2 < 0.1
    @test σ_error2 < 0.1

    pp_est1 = fit(PoissonProcess{Float32,Normal}, h1)
    l = logdensityof(pp, h1)
    l_est = logdensityof(pp_est1, h1)
    @test l_est > l
end

@testset "Type promotion in ground_intensity_bound" begin
    pp32 = PoissonProcess(1.0f0)
    h32 = History(Float32[], 0.0f0, 1.0f0)
    tup = ground_intensity_bound(pp32, 0.0f0, h32)
    @test typeof(tup[1]) === typeof(tup[2]) === Float32   # Float32 preserved
    @test tup[2] === typemax(Float32)

    # Mixed: Float32 λ + Float64 t → both Float64
    h64 = History(Float64[], 0.0, 1.0)
    tup = ground_intensity_bound(pp32, 0.0, h64)
    @test typeof(tup[1]) === typeof(tup[2]) === Float64
end

@testset "Simulation bounds" begin
    pp_b = PoissonProcess(2.0)
    # Integer and mixed bounds are converted to floating point
    @test simulate(Xoshiro(1), pp_b, 0, 10) isa History{Float64}
    @test simulate(Xoshiro(1), pp_b, 0, 10.0) isa History{Float64}
    @test simulate(Xoshiro(1), pp_b, 0.0f0, 10.0f0) isa History{Float32}
    @test simulate(Xoshiro(1), PoissonProcess(2.0f0), 0, 10.0f0) isa History{Float32}
    @test simulate_ogata(Xoshiro(1), pp_b, 0, 10) isa History{Float64}
    @test_throws DomainError simulate(pp_b, 10.0, 5.0)
    @test_throws DomainError simulate(pp_b, 1.0, 1.0)
    @test_throws DomainError simulate(pp_b, 0.0, Inf)
    @test_throws DomainError simulate(pp_b, -Inf, 0.0)
    @test_throws DomainError simulate_ogata(Xoshiro(1), pp_b, 0.0, Inf)
end

@testset "Bare type fit" begin
    h_bare = simulate(Xoshiro(3), PoissonProcess(2.0), 0.0, 100.0)
    @test fit(PoissonProcess, h_bare) == fit(PoissonProcess{Float64,NoMarks}, h_bare)
    @test fit(PoissonProcess, [h_bare, h_bare]).λ ≈ nb_events(h_bare) / 100
    @test fit(PoissonProcess, History(Float32[1], 0.0f0, 2.0f0)) isa PoissonProcess{Float32}
    @test_throws ArgumentError fit(PoissonProcess, History([1.0], 0.0, 2.0, [0.5]))
end
