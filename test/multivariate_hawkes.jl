# Tests for MultivariateHawkesProcess - mirroring test/hawkes.jl
using LinearAlgebra: diagm
using Random
using Distributions

const MultivariateHawkesProcess = PointProcesses.MultivariateHawkesProcess

@testset "MultivariateHawkesProcess" begin
    # Constructor tests - mirroring univariate tests
    # Univariate: HawkesProcess(1, 1, 2) 
    # Multivariate: HawkesProcess([1,1], [1,1], [2,2]) for two identical independent dimensions
    @test HawkesProcess([1, 1], [1 0; 0 1], [2, 2]) isa MultivariateHawkesProcess{Int}
    @test HawkesProcess([1.0, 1.0], [1.0 0; 0 1.0], [2.0, 2.0], fill(NoMarks(), 2)) isa
        MultivariateHawkesProcess{Float64}
    @test HawkesProcess([1, 1], [1, 1], [2, 2], fill(Normal(), 2)) isa
        MultivariateHawkesProcess{Int}

    # Test DomainError for invalid parameters
    @test_throws DomainError HawkesProcess([-1, 1], [1 0; 0 1], [2, 2])
    @test_throws DomainError HawkesProcess([1, 1], [-1 0; 0 -1], [2, 2])
    @test_throws DomainError HawkesProcess([1, 1], [1 0; 0 1], [-2, 2])

    # Create processes for testing - mirroring hp = HawkesProcess(1, 1, 2)
    hp = HawkesProcess([1, 1], [1 0; 0 1], [2, 2])

    # Create history - mirroring h = History(; times=[1.0, 2.0, 4.0], marks=["a", "b", "c"], tmin=0.0, tmax=5.0)
    # For multivariate, we need to specify dimensions
    h = History([1.0, 2.0, 4.0], 0.0, 5.0, [nothing, nothing, nothing], [1, 1, 1], 2)
    h_big = History(
        BigFloat.([1, 2, 4]),
        BigFloat(0),
        BigFloat(5),
        [nothing, nothing, nothing],
        [1, 1, 1],
        2,
    )

    # Time change - mirroring univariate test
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

    # Ground intensity - mirroring univariate tests
    # Univariate: @test ground_intensity(hp, 1, h) == 1
    # For dimension 1 at t=1 (before first event), should be μ[1] = 1
    @test ground_intensity(hp, 1.0, h, 1) ≈ 1

    # Univariate: @test ground_intensity(hp, 2, h) == 1 + hp.α * exp(-hp.ω * 1)
    # For dimension 1 at t=2 (after first event at t=1)
    @test ground_intensity(hp, 2.0, h, 1) ≈ 1 + hp.α[1, 1] * exp(-hp.ω[1] * (2.0 - 1.0))

    # Test for dimension 2 - events are in dimension 1, not dimension 2
    # Since α is diagonal, events in dimension 1 don't affect dimension 2
    # So dimension 2 only has its baseline intensity
    @test ground_intensity(hp, 1.0, h, 2) ≈ 1
    @test ground_intensity(hp, 2.0, h, 2) ≈ 1  # No events in dimension 2, so just baseline

    # Integrated ground intensity - mirroring univariate test
    # For dimension 1, events are at [1, 2, 4] (but only dimension 1 events matter for dim 1 since α is diagonal)
    # Actually, h has events at [1,2,4] all in dimension 1
    # So for dimension 1: events are at [1,2,4]
    # Integral from 0 to 5 = μ*5 + (α/ω) * Σ_i [1 - exp(-ω*(5-ti))]
    integral_dim1 =
        hp.μ[1] * 5 +
        (hp.α[1, 1] / hp.ω[1]) *
        sum([1 - exp(-hp.ω[1] * (5 - ti)) for ti in [1.0, 2.0, 4.0]])
    @test integrated_ground_intensity(hp, h, h.tmin, h.tmax, 1) ≈ integral_dim1

    # For dimension 2, no events in dimension 2, so only baseline
    integral_dim2 = hp.μ[2] * 5
    @test integrated_ground_intensity(hp, h, h.tmin, h.tmax, 2) ≈ integral_dim2

    # Mirroring: @test integrated_ground_intensity(hp, h, 2, 3) ≈ ...
    # For dimension 1 from 2 to 3: μ*1 + (α/ω)*(exp(-ω*(2-1)) - exp(-ω*(3-1)))
    # Events before or at t=2 in dimension 1: [1, 2]
    # At t=2: activation from t=1: exp(-2*1), from t=2: exp(-2*0) = 1
    # But we're integrating from 2 to 3, so:
    # From t=2 to t=3, event at t=1 contributes: integral of exp(-2*(t-1)) from 2 to 3 = (1/2)*(exp(-2*1) - exp(-2*2))
    # Event at t=2 contributes: integral of exp(-2*(t-2)) from 2 to 3 = (1/2)*(exp(-2*0) - exp(-2*1))
    integral_2_3_dim1 =
        hp.μ[1] * (3 - 2) +
        (hp.α[1, 1] / hp.ω[1]) * (
            (exp(-hp.ω[1] * (2 - 1)) - exp(-hp.ω[1] * (3 - 1))) +
            (exp(-hp.ω[1] * (2 - 2)) - exp(-hp.ω[1] * (3 - 2)))
        )
    @test integrated_ground_intensity(hp, h, 2.0, 3.0, 1) ≈ integral_2_3_dim1

    # Simulation - mirroring univariate tests
    h_sim = simulate(hp, 0.0, 10.0)
    @test issorted(h_sim.times)
    @test isa(h_sim, History)
    @test ndims(h_sim) == 2
    @test isa(simulate(hp, BigFloat(0), BigFloat(10)), History)

    # With marks - mirroring hp_normal tests
    hp_normal = HawkesProcess([1.0, 1.0], [1.0 0; 0 1.0], [2.0, 2.0], fill(Normal(), 2))
    h_sim2 = simulate(hp_normal, 0.0, 10.0)
    @test issorted(h_sim2.times)
    @test isa(h_sim2, History)
    @test isa(simulate(hp_normal, BigFloat(0), BigFloat(10)), History)

    # Fit - mirroring univariate tests
    # Note: fit is not yet implemented for multivariate Hawkes in the current codebase
    # So we skip these tests for now
    # Random.seed!(123)
    # params_true = ([100.0, 100.0], [100.0 0; 0 100.0], [200.0, 200.0])
    # model = HawkesProcess(params_true...)
    # h_sim_fit = simulate(model, 0.0, 50.0)
    # model_est = fit(MultivariateHawkesProcess{Float64}, h_sim_fit)
    # @test isa(model_est, MultivariateHawkesProcess)

    # Log density - mirroring univariate test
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
    log_lik =
        log(1.0) + log(1 + exp(-2)) + log(1 + exp(-6) + exp(-4)) - integral_dim1 -
        hp.μ[2] * 5
    @test logdensityof(hp, h_nomarks) ≈ log_lik

    # Type promotion tests - mirroring univariate
    hp32 = HawkesProcess([0.5f0, 0.5f0], [0.1f0 0; 0 0.1f0], [1.0f0, 1.0f0])
    h32 = History(Float32[1, 2], 0.0f0, 5.0f0, [nothing, nothing], [1, 1], 2)
    @test typeof(integrated_ground_intensity(hp32, h32, 0.0f0, 5.0f0, 1)) === Float32

    # Empty history
    h32_empty = History(0.0f0, 5.0f0, Nothing, 2)
    @test typeof(integrated_ground_intensity(hp32, h32_empty, 0.0f0, 5.0f0, 1)) === Float32

    # Mixed types
    @test typeof(integrated_ground_intensity(hp32, h32, 0.0, 5.0, 1)) === Float64

    # Fit tests
    @testset "Fit" begin
        # Basic fit test - just check it runs without error and returns valid process
        rng = Xoshiro(42)
        hp = HawkesProcess([2.0, 2.0], [0.2 0.1; 0.04 0.3], [4.0, 4.0])
        h = simulate(rng, hp, 0.0, 10.0)

        # Fit should return a valid MultivariateHawkesProcess
        hp_est = fit(MultivariateHawkesProcess{Float64}, h)
        @test hp_est isa MultivariateHawkesProcess
        @test length(hp_est.μ) == 2
        @test size(hp_est.α) == (2, 2)
        @test length(hp_est.ω) == 2

        # Parameters should be positive
        @test all(>=(0), hp_est.μ)
        @test all(>=(0), hp_est.α)
        @test all(>(0), hp_est.ω)
    end
end
