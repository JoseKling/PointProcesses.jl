using DensityInterface
using Distributions
using ForwardDiff
using PointProcesses
using Random
using Statistics
using Test

rng = Random.seed!(63)
λ = [1.0, 2.0, 3.0]
mark_dists = [Normal(), Exponential(1.0), Uniform(0, 1)]

pp1 = PoissonProcess(λ, mark_dists)
pp2 = PoissonProcess(λ)
pp3 = PoissonProcess(λ, Normal())

@testset "Constructors" begin
    @test pp1 isa MultivariatePoissonProcess
    @test pp2 isa MultivariatePoissonProcess
    @test pp3 isa MultivariatePoissonProcess
end

@testset "Interface" begin
    h = History([[0.1, 0.7], [0.3], [0.5]], 0, 1, [[0.0, 0.0], [0.0], [0.0]])

    @test contains(string(pp1), "MultivariatePoissonProcess")
    @test DensityKind(pp1) == HasDensity()

    @test ndims(pp1) == 3
    @test ndims(pp2) == 3
    @test ndims(pp3) == 3

    @test ground_intensity(pp1, 0, h) == λ
    @test ground_intensity(pp1, 0, h, 2) == λ[2]
    @test mark_distribution(pp1, 0, h) == mark_dists
    @test mark_distribution(pp1, 0, h, 2) == mark_dists[2]
    @test intensity(pp1, 0, 0, h) ==
        [intensity(pp1.processes[d], 0, 0, h) for d in 1:ndims(pp1)]
    @test intensity(pp1, 0, 0, h, 1) == intensity(pp1.processes[1], 0, 0, h)
    @test log_intensity(pp1, 0, 0, h) ≈
        [log_intensity(pp1.processes[d], 0, 0, h) for d in 1:ndims(pp1)]
    @test log_intensity(pp1, 0, 0, h, 1) ≈ log_intensity(pp1.processes[1], 0, 0, h)
    @test ground_intensity_bound(pp1, 0.0, h) == [(1.0, Inf), (2.0, Inf), (3.0, Inf)]
    @test ground_intensity_bound(pp1, 0.0, h, 1) == (1.0, Inf)
    @test integrated_ground_intensity(pp1, h, 0, 1) == [1.0, 2.0, 3.0]
    @test integrated_ground_intensity(pp1, h, 0, 1, 1) == 1.0

    h1 = simulate(rng, pp2, 0.0, 1000.0)

    f1(λ) = logdensityof(PoissonProcess(λ), h1)
    gf = ForwardDiff.gradient(f1, 10 * ones(3))

    @test all(gf .< 0)

    # The process and the history must have the same number of dimensions
    h_2d = History([[0.5], [0.6]], 0.0, 1.0)
    @test_throws DimensionMismatch logdensityof(pp2, h_2d)
    @test_throws DimensionMismatch logdensityof(pp2, History([0.5], 0.0, 1.0))
    @test_throws DimensionMismatch time_change(h_2d, pp2)
    @test_throws DimensionMismatch fit(fill(PoissonProcess{Float64,NoMarks}, 3), h_2d)
end

@testset "Simulation" begin
    pp0 = PoissonProcess([0.0, 1.0, 0.0])
    bpp = BoundedPointProcess(pp1, 0.0, 1000.0)
    h1 = simulate(rng, pp1, 0.0, 1000.0)
    h2 = simulate(rng, pp0, 0.0, 1000.0)
    h3 = simulate(rng, bpp)

    @test nb_events(h1) > 0
    @test nb_events(h2) > 0
    @test nb_events(h3) > 0
    @test ndims(h1) == 3
    @test ndims(h2) == 3
    @test ndims(h3) == 3
    @test issorted(event_times(h1))
    @test issorted(event_times(h2))

    @test all(event_marks(h2) .== nothing)
    @test isempty(event_times(h2, 1))
    @test isempty(event_times(h2, 3))
end

@testset "Fitting" begin
    h1 = simulate(rng, pp2, 0.0, 1000.0)
    h2 = History(fill(rand(100) .* 1000, 3), 0.0, 1000.0)

    pp_est1 = fit(fill(PoissonProcess{Float64,NoMarks}, 3), h1)
    pp_est2 = fit(fill(PoissonProcess{Float64,NoMarks}, 3), h2)
    λ_est1 = [pp_est1.processes[d].λ for d in 1:ndims(pp_est1)]
    λ_est2 = [pp_est2.processes[d].λ for d in 1:ndims(pp_est2)]

    λ_error1 = mean(abs, λ_est1 - λ)
    λ_error2 = mean(abs, λ_est2 - λ)

    l = logdensityof(pp2, h1)
    l_est = logdensityof(pp_est1, h1)

    @test λ_error1 < λ_error2
    @test l_est > l

    pp_marks = PoissonProcess([1, 1], Normal())
    h_marks = simulate(pp_marks, 0.0, 1000.0)
    pp_est_marks = fit(fill(PoissonProcess{Float64,Normal}, 2), h_marks)
    @test pp_est_marks isa MultivariatePoissonProcess
    @test pp_est_marks.processes[1].mark_dist isa Normal
    @test logdensityof(pp_est_marks, h_marks) >= logdensityof(pp_marks, h_marks)
end

@testset "Time change" begin
    h = History([[1.7], [1.3, 1.4], [1.1, 1.5, 1.9]], 1.0, 2.0)
    h_transf = time_change(h, pp2)

    @test h_transf.tmin == 0.0
    @test h_transf.tmax == 3.0
    @test nb_events(h_transf) == nb_events(h)
    @test all(event_times(h_transf) .≈ sort([0.7, 0.6, 0.8, 0.3, 1.5, 2.7]))
    @test event_dims(h_transf) == [3, 2, 1, 2, 3, 3]
end

@testset "MultivariatePoissonProcessPrior" begin
    α = [1.0, 2.0, 3.0]
    β = 0.5

    h = simulate(pp2, 0.0, 1000.0)
    prior = MultivariatePoissonProcessPrior(α, β)
    pp_est = fit_map(MultivariatePoissonProcess, prior, h)

    l = logdensityof(prior, pp_est)

    @test l isa Real
    @test isfinite(l)

    # The prior is a Gamma(α[d], rate β) density on each rate λ[d]
    pp_ab = PoissonProcess([1.0, 2.0, 0.5])
    @test logdensityof(prior, pp_ab) ≈
        sum(logpdf(Gamma(α[d], inv(β)), [1.0, 2.0, 0.5][d]) for d in 1:3)

    # MAP = posterior mode = (n_d + α_d - 1) / (T + β), clamped at 0
    h_small = History([[1.0, 2.0, 3.0], [4.0], Float64[]], 0.0, 5.0)
    prior_small = MultivariatePoissonProcessPrior([3.0, 0.5, 0.5], 0.5)
    pp_map = fit_map(MultivariatePoissonProcess, prior_small, h_small)
    @test [p.λ for p in pp_map.processes] ≈ [5.0, 0.5, 0.0] ./ 5.5

    # A univariate history counts as dimension 1
    h_uni = History([1.0, 2.0, 3.0], 0.0, 5.0)
    prior_uni = MultivariatePoissonProcessPrior([2.0], 1.0)
    pp_map_uni = fit_map(MultivariatePoissonProcess, prior_uni, h_uni)
    @test pp_map_uni.processes[1].λ ≈ (3 + 2 - 1) / (5 + 1)

    # Keyword arguments (e.g. an `rng` passed by generic code) do not break the call
    @test [
        p.λ for p in
        fit_map(MultivariatePoissonProcess, prior_small, h_small; rng=Xoshiro(1)).processes
    ] ≈ [5.0, 0.5, 0.0] ./ 5.5
    # Several histories, with and without weights
    @test [
        p.λ for p in
        fit_map(
            MultivariatePoissonProcess, prior_small, [h_small, h_small], [1.0, 1.0]
        ).processes
    ] ≈ [8.0, 1.5, 0.0] ./ 10.5

    # The histories must have as many dimensions as the prior
    prior_2d = MultivariatePoissonProcessPrior([1.0, 1.0], 1.0)
    @test_throws DimensionMismatch fit_map(MultivariatePoissonProcess, prior_2d, h_small)
    @test_throws DimensionMismatch fit_map(MultivariatePoissonProcess, prior_2d, [h_small])
    @test_throws DimensionMismatch fit_map(MultivariatePoissonProcess, prior_2d, h_uni)
    # Sufficient statistics do not know the dimensions, but an event in dimension 3 is caught
    ss_3d = suffstats(MultivariatePoissonProcess, History([[0.1], [0.2], [0.3]], 0.0, 1.0))
    @test_throws DimensionMismatch fit_map(MultivariatePoissonProcess, prior_2d, ss_3d)
end
