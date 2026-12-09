# Tests for MultivariateHawkesProcess - mirroring test/hawkes.jl
using LinearAlgebra: diagm
using Random
using Distributions

const MultivariateHawkesProcess = PointProcesses.MultivariateHawkesProcess

hp = HawkesProcess([1, 1], [1 0; 0 1], [2, 2])
h = History([1.0, 2.0, 4.0], 0.0, 5.0, [nothing, nothing, nothing], [1, 1, 1], 2)
h_big = History(
    BigFloat.([1, 2, 4]),
    BigFloat(0),
    BigFloat(5),
    [nothing, nothing, nothing],
    [1, 1, 1],
    2,
)

@testset "Constructors" begin
    # Univariate: HawkesProcess(1, 1, 2)
    # Multivariate: HawkesProcess([1,1], [1,1], [2,2]) for two identical independent dimensions
    @test HawkesProcess([1, 1], [1 0; 0 1], [2, 2]) isa MultivariateHawkesProcess{Int}
    @test HawkesProcess([1.0, 1.0], [1.0 0; 0 1.0], [2.0, 2.0], fill(NoMarks(), 2)) isa
        MultivariateHawkesProcess{Float64}
    @test HawkesProcess([1, 1], [1, 1], [2, 2], fill(Normal(), 2)) isa
        MultivariateHawkesProcess{Int}

    # Vector α: independent marginal processes without marks
    hp_diag = HawkesProcess([1, 1], [1, 1], [2, 2])
    @test hp_diag.α == [1 0; 0 1]
    @test hp_diag.mark_dist == fill(NoMarks(), 2)

    # DomainError for invalid parameters
    @test_throws DomainError HawkesProcess([-1, 1], [1 0; 0 1], [2, 2])
    @test_throws DomainError HawkesProcess([1, 1], [-1 0; 0 -1], [2, 2])
    @test_throws DomainError HawkesProcess([1, 1], [1 0; 0 1], [-2, 2])

    # DimensionMismatch for inconsistent dimensions
    @test_throws DimensionMismatch HawkesProcess([1, 1], [1 0; 0 1], [2, 2], [NoMarks()])
    @test_throws DimensionMismatch HawkesProcess([1, 1], [1 0 0; 0 1 0], [2, 2])
    @test_throws DimensionMismatch HawkesProcess([1, 1], [1 0; 0 1], [2])
end

@testset "Time change" begin
    h_transf = time_change(h, hp)
    integral_dim1 =
        (hp.μ[1] * duration(h)) +
        (hp.α[1, 1] / hp.ω[1]) * sum([1 - exp(-hp.ω[1] * (h.tmax - ti)) for ti in h.times])

    @test isa(h_transf, typeof(h))
    @test h_transf.tmin ≈ 0
    # For multivariate, tmax is more complex - we just check it's reasonable
    @test h_transf.tmax > 0
    @test nb_events(h_transf) == nb_events(h)
    @test isa(time_change(h_big, hp), typeof(h_big))
end

@testset "Ground intensity" begin
    # For dimension 1 at t=1 (before first event), should be μ[1] = 1
    @test ground_intensity(hp, 1.0, h, 1) ≈ 1

    # For dimension 1 at t=2 (after first event at t=1)
    @test ground_intensity(hp, 2.0, h, 1) ≈ 1 + hp.α[1, 1] * exp(-hp.ω[1] * (2.0 - 1.0))

    # Dimension 2 has no events, so only the baseline intensity
    @test ground_intensity(hp, 1.0, h, 2) ≈ 1
    @test ground_intensity(hp, 2.0, h, 2) ≈ 1

    # Bound: μ plus the maximal contribution of past events
    B, L = ground_intensity_bound(hp, 5.0, h, 1)
    @test B ≈ hp.μ[1] + hp.α[1, 1] * nb_events(h, 1)
    @test B >= ground_intensity(hp, 4.5, h, 1)
    @test L > 0
end

@testset "Integrated ground intensity" begin
    # For dimension 1: events are at [1,2,4], all in dimension 1
    # Integral from 0 to 5 = μ*5 + (α/ω) * Σ_i [1 - exp(-ω*(5-ti))]
    integral_dim1 =
        hp.μ[1] * 5 +
        (hp.α[1, 1] / hp.ω[1]) *
        sum([1 - exp(-hp.ω[1] * (5 - ti)) for ti in [1.0, 2.0, 4.0]])
    @test integrated_ground_intensity(hp, h, h.tmin, h.tmax, 1) ≈ integral_dim1

    # For dimension 2, no events, so only baseline
    integral_dim2 = hp.μ[2] * 5
    @test integrated_ground_intensity(hp, h, h.tmin, h.tmax, 2) ≈ integral_dim2

    # From 2 to 3, both events at t=1 and t=2 contribute
    integral_2_3_dim1 =
        hp.μ[1] * (3 - 2) +
        (hp.α[1, 1] / hp.ω[1]) * (
            (exp(-hp.ω[1] * (2 - 1)) - exp(-hp.ω[1] * (3 - 1))) +
            (exp(-hp.ω[1] * (2 - 2)) - exp(-hp.ω[1] * (3 - 2)))
        )
    @test integrated_ground_intensity(hp, h, 2.0, 3.0, 1) ≈ integral_2_3_dim1
end

@testset "Simulation" begin
    h_sim = simulate(hp, 0.0, 10.0)
    @test issorted(h_sim.times)
    @test isa(h_sim, History)
    @test ndims(h_sim) == 2
    @test isa(simulate(hp, BigFloat(0), BigFloat(10)), History)

    # With marks
    hp_normal = HawkesProcess([1.0, 1.0], [1.0 0; 0 1.0], [2.0, 2.0], fill(Normal(), 2))
    h_sim2 = simulate(hp_normal, 0.0, 10.0)
    @test issorted(h_sim2.times)
    @test isa(h_sim2, History)
    @test isa(simulate(hp_normal, BigFloat(0), BigFloat(10)), History)
end

@testset "Mark distribution" begin
    hp_normal = HawkesProcess([1.0, 1.0], [1.0 0; 0 1.0], [2.0, 2.0], fill(Normal(), 2))
    @test mark_distribution(hp, 2.0, h, 1) == Dirac(nothing)
    @test mark_distribution(hp_normal, 2.0, h, 1) == Normal()
end

@testset "Log density" begin
    h_nomarks = History(h.times, h.tmin, h.tmax, [nothing, nothing, nothing], [1, 1, 1], 2)

    # Expected log density:
    # Events are at [1,2,4] all in dimension 1
    # For dimension 1 at each event:
    #   At t=1: λ = μ = 1
    #   At t=2: λ = μ + α*exp(-ω*(2-1)) = 1 + 1*exp(-2*1) = 1 + exp(-2)
    #   At t=4: λ = μ + α*exp(-ω*(4-1)) + α*exp(-ω*(4-2)) = 1 + exp(-6) + exp(-4)
    # For dimension 2: no events, so no positive contribution
    #
    # log p = Σ log(λ_i at event i) - Σ integrated_intensity over [0,5] for each dimension
    integral_dim1 =
        hp.μ[1] * 5 +
        (hp.α[1, 1] / hp.ω[1]) *
        sum([1 - exp(-hp.ω[1] * (5 - ti)) for ti in [1.0, 2.0, 4.0]])
    log_lik =
        log(1.0) + log(1 + exp(-2)) + log(1 + exp(-6) + exp(-4)) - integral_dim1 -
        hp.μ[2] * 5
    @test logdensityof(hp, h_nomarks) ≈ log_lik

    # Empty history: only the integrated intensity term remains
    h_empty = History(0.0, 5.0, Nothing, 2)
    @test logdensityof(hp, h_empty) ≈ -(hp.μ[1] + hp.μ[2]) * 5

    # -Inf when a mark has zero density under NoMarks
    h_wrongmarks = History(h.times, h.tmin, h.tmax, [1.0, 2.0, 3.0], [1, 1, 1], 2)
    @test logdensityof(hp, h_wrongmarks) == -Inf
end

@testset "Show" begin
    shown = sprint(show, hp)
    @test occursin("MultivariateHawkesProcess", shown)
    @test occursin("μ = ", shown)
    @test occursin("α = ", shown)
    @test occursin("ω = ", shown)
    @test occursin("Mark distribution: ", shown)
end

@testset "Type promotion" begin
    hp32 = HawkesProcess([0.5f0, 0.5f0], [0.1f0 0; 0 0.1f0], [1.0f0, 1.0f0])
    h32 = History(Float32[1, 2], 0.0f0, 5.0f0, [nothing, nothing], [1, 1], 2)
    @test typeof(integrated_ground_intensity(hp32, h32, 0.0f0, 5.0f0, 1)) === Float32

    # Empty history
    h32_empty = History(0.0f0, 5.0f0, Nothing, 2)
    @test typeof(integrated_ground_intensity(hp32, h32_empty, 0.0f0, 5.0f0, 1)) === Float32

    # Mixed types
    @test typeof(integrated_ground_intensity(hp32, h32, 0.0, 5.0, 1)) === Float64
end

@testset "Fit" begin
    # Basic fit test - just check it runs without error and returns valid process
    rng = Xoshiro(42)
    hp_fit = HawkesProcess([2.0, 2.0], [0.2 0.1; 0.04 0.3], [4.0, 4.0])
    h_fit = simulate(rng, hp_fit, 0.0, 10.0)

    # Fit should return a valid MultivariateHawkesProcess
    hp_est = fit(MultivariateHawkesProcess{Float64}, h_fit)
    @test hp_est isa MultivariateHawkesProcess
    @test length(hp_est.μ) == 2
    @test size(hp_est.α) == (2, 2)
    @test length(hp_est.ω) == 2

    # Parameters should be positive
    @test all(>=(0), hp_est.μ)
    @test all(>=(0), hp_est.α)
    @test all(>(0), hp_est.ω)
end
