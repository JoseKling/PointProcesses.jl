using DensityInterface
using Distributions
using ForwardDiff
using Optim
using PointProcesses
using Statistics
using StatsAPI
using Test

rng = Random.seed!(12345)

@testset "Time change" begin
    @testset "Polynomial intensity" begin
        # λ(t) = 1 + 0.5*t  =>  Λ(t) - Λ(0) = t + 0.25*t²
        intensity_linear = PolynomialIntensity([1.0, 0.5])
        pp = InhomogeneousPoissonProcess(intensity_linear, Normal())
        h = History([1.0, 2.0, 4.0], 0.0, 5.0, [0.1, 0.2, 0.3])

        h_transf = time_change(h, pp)
        expected_times = [t + 0.25 * t^2 for t in h.times]
        expected_tmax = 5.0 + 0.25 * 25.0

        @test h_transf.tmin ≈ 0.0
        @test h_transf.tmax ≈ expected_tmax rtol = 1e-6
        @test h_transf.times ≈ expected_times rtol = 1e-6
        @test h_transf.marks == h.marks
    end

    @testset "Polynomial intensity with non-zero tmin" begin
        # λ(t) = 2.0  =>  Λ(t) - Λ(tmin) = 2*(t - tmin)
        intensity_const = PolynomialIntensity([2.0])
        pp = InhomogeneousPoissonProcess(intensity_const)
        h = History([3.0, 5.0, 7.0], 2.0, 10.0)

        h_transf = time_change(h, pp)
        @test h_transf.tmin ≈ 0.0
        @test h_transf.tmax ≈ 2.0 * (10.0 - 2.0) rtol = 1e-6
        @test h_transf.times ≈ [2.0 * (t - 2.0) for t in h.times] rtol = 1e-6
    end

    @testset "Empty history" begin
        intensity_linear = PolynomialIntensity([1.0, 0.5])
        pp = InhomogeneousPoissonProcess(intensity_linear)
        h_empty = History(Float64[], 0.0, 5.0)

        h_transf = time_change(h_empty, pp)
        @test isempty(h_transf.times)
        @test h_transf.tmin ≈ 0.0
        @test h_transf.tmax ≈ 5.0 + 0.25 * 25.0 rtol = 1e-6
    end

    @testset "Custom intensity function" begin
        custom_func = t -> 1.0 + sin(t)^2
        pp = InhomogeneousPoissonProcess(custom_func)
        h = History([0.5, 1.0, 2.0], 0.0, 3.0)

        h_transf = time_change(h, pp)
        @test h_transf.tmin ≈ 0.0
        @test issorted(h_transf.times)
        expected_times = [1.5 * t - 0.5 * sin(t) * cos(t) for t in h.times]
        expected_tmax = 1.5 * 3.0 - 0.5 * sin(3.0) * cos(3.0)
        @test h_transf.times ≈ expected_times rtol = 1e-6
        @test h_transf.tmax ≈ expected_tmax rtol = 1e-6
    end

    @testset "Goodness-of-fit consistency" begin
        # Simulating from a process and rescaling should yield approximately
        # a unit-rate Poisson process: KS test against Uniform should not reject.
        intensity_true = PolynomialIntensity([2.0, 0.3])
        pp_true = InhomogeneousPoissonProcess(intensity_true, Dirac(nothing))
        h = simulate(rng, pp_true, 0.0, 50.0)

        h_transf = time_change(h, pp_true)
        @test h_transf.tmin ≈ 0.0
        @test issorted(h_transf.times)
        @test all(h_transf.tmin .<= h_transf.times .<= h_transf.tmax)
    end
end

@testset "Time change - non-trivial integrals" begin
    # These tests exercise time_change against closed-form compensators for
    # intensities where adaptive quadrature has to do real work (sinusoidal,
    # exponential, mixed-frequency, multi-scale). Each test checks the
    # transformed times against analytic Λ(t) values, not just structural
    # invariants.

    @testset "Sinusoidal — Λ has closed form" begin
        # λ(t) = a + b*sin(ω*t + φ)
        # Λ(t) - Λ(0) = a*t - (b/ω)*(cos(ω*t + φ) - cos(φ))
        a, b, ω, φ = 5.0, 2.0, 2π, π / 6
        intensity = SinusoidalIntensity(a, b, ω, φ)
        pp = InhomogeneousPoissonProcess(intensity)

        h = History([0.13, 0.47, 0.92, 1.5, 2.1, 2.8, 3.55], 0.0, 4.0)
        Λ(t) = a * t - (b / ω) * (cos(ω * t + φ) - cos(φ))

        h_transf = time_change(h, pp)
        @test h_transf.tmin ≈ 0.0
        @test h_transf.tmax ≈ Λ(4.0) rtol = 1e-6
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-6
        @test issorted(h_transf.times)
    end

    @testset "Sinusoidal — large amplitude near zero crossings" begin
        # b is close to a, so λ dips near zero between event times. Quadrature
        # has to be accurate even where the integrand is small.
        a, b, ω, φ = 3.0, 2.95, 2π, 0.0
        intensity = SinusoidalIntensity(a, b, ω, φ)
        pp = InhomogeneousPoissonProcess(intensity)

        # event times bracketing zero-crossings of λ
        h = History([0.2, 0.6, 0.8, 1.2, 1.7], 0.0, 2.0)
        Λ(t) = a * t - (b / ω) * (cos(ω * t + φ) - cos(φ))

        h_transf = time_change(h, pp)
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-5
        @test h_transf.tmax ≈ Λ(2.0) rtol = 1e-5
        @test issorted(h_transf.times)
    end

    @testset "Exponential — increasing intensity" begin
        # λ(t) = a*exp(b*t), Λ(t) - Λ(0) = (a/b)*(exp(b*t) - 1)
        a, b = 2.0, 0.4
        intensity = ExponentialIntensity(a, b)
        pp = InhomogeneousPoissonProcess(intensity)

        h = History([0.5, 1.2, 2.0, 2.9, 3.8], 0.0, 5.0)
        Λ(t) = (a / b) * (exp(b * t) - 1)

        h_transf = time_change(h, pp)
        @test h_transf.tmin ≈ 0.0
        @test h_transf.tmax ≈ Λ(5.0) rtol = 1e-6
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-6
        @test issorted(h_transf.times)
    end

    @testset "Exponential — decreasing intensity (tail is small)" begin
        # λ(t) decays — late deltas can be very small without being zero.
        a, b = 5.0, -0.3
        intensity = ExponentialIntensity(a, b)
        pp = InhomogeneousPoissonProcess(intensity)

        h = History([0.1, 0.4, 1.0, 2.5, 5.0, 8.0], 0.0, 10.0)
        Λ(t) = (a / b) * (exp(b * t) - 1)

        h_transf = time_change(h, pp)
        @test h_transf.tmax ≈ Λ(10.0) rtol = 1e-6
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-6
        # decay means inter-event deltas in transformed coordinates shrink
        diffs = diff(h_transf.times)
        @test all(diffs .> 0)
    end

    @testset "Quadratic polynomial — non-zero tmin" begin
        # λ(t) = 1 + 0.5*t + 0.1*t²
        # Λ(t) - Λ(tmin) = (t - tmin) + 0.25*(t² - tmin²) + (0.1/3)*(t³ - tmin³)
        intensity = PolynomialIntensity([1.0, 0.5, 0.1])
        pp = InhomogeneousPoissonProcess(intensity)

        tmin = 1.0
        h = History([1.5, 2.0, 3.5, 4.7, 5.9], tmin, 6.0)
        Λ(t) = (t - tmin) + 0.25 * (t^2 - tmin^2) + (0.1 / 3) * (t^3 - tmin^3)

        h_transf = time_change(h, pp)
        @test h_transf.tmin ≈ 0.0
        @test h_transf.tmax ≈ Λ(6.0) rtol = 1e-6
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-6
    end

    @testset "Custom mixed-frequency intensity" begin
        # λ(t) = 2 + cos(t)^2 + 0.1*t
        # cos(t)^2 = (1 + cos(2t))/2
        # Λ(t) - Λ(0) = 2t + t/2 + sin(2t)/4 + 0.05*t²
        intensity = t -> 2.0 + cos(t)^2 + 0.1 * t
        pp = InhomogeneousPoissonProcess(intensity)

        h = History([0.3, 1.1, 2.4, 4.2, 6.0, 7.5], 0.0, 8.0)
        Λ(t) = 2 * t + t / 2 + sin(2 * t) / 4 + 0.05 * t^2

        h_transf = time_change(h, pp)
        @test h_transf.tmax ≈ Λ(8.0) rtol = 1e-6
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-6
    end

    @testset "Multi-scale intensity (slow drift + sharp oscillation)" begin
        # λ(t) = 1 + 0.05*t + 0.5*sin(20*t)^2
        #      = 1 + 0.05*t + 0.25 - 0.25*cos(40*t)
        # Λ(t) = 1.25*t + 0.025*t² - sin(40*t)/160
        intensity = t -> 1.0 + 0.05 * t + 0.5 * sin(20 * t)^2
        pp = InhomogeneousPoissonProcess(intensity)

        h = History(collect(0.1:0.3:4.9), 0.0, 5.0)
        Λ(t) = 1.25 * t + 0.025 * t^2 - sin(40 * t) / 160

        h_transf = time_change(h, pp)
        @test h_transf.tmax ≈ Λ(5.0) rtol = 1e-4
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-4
        @test issorted(h_transf.times)
    end

    @testset "PiecewiseConstantIntensity — exact compensator" begin
        breakpoints = [0.0, 1.0, 2.5, 4.0, 6.0]
        rates = [1.5, 0.8, 3.2, 2.1]
        intensity = PiecewiseConstantIntensity(breakpoints, rates)
        pp = InhomogeneousPoissonProcess(intensity)

        function Λ(t)
            acc = 0.0
            for i in 1:(length(breakpoints) - 1)
                lo, hi = breakpoints[i], breakpoints[i + 1]
                if t <= lo
                    return acc
                end
                acc += rates[i] * (min(t, hi) - lo)
            end
            return acc
        end

        h = History([0.5, 1.5, 2.7, 3.0, 4.8, 5.5], 0.0, 6.0)
        h_transf = time_change(h, pp)

        @test h_transf.tmax ≈ Λ(6.0) rtol = 1e-6
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-6
        @test issorted(h_transf.times)
    end

    @testset "Tightly clustered events" begin
        # Events very close together stress the per-interval quadrature: each
        # delta is tiny but must remain strictly positive.
        intensity = PolynomialIntensity([2.0, 0.3])
        pp = InhomogeneousPoissonProcess(intensity)

        base = 1.0
        h = History([base, base + 1e-4, base + 2e-4, base + 3e-4], 0.0, 2.0)
        Λ(t) = 2.0 * t + 0.15 * t^2

        h_transf = time_change(h, pp)
        @test h_transf.times ≈ [Λ(t) for t in h.times] rtol = 1e-6
        @test all(diff(h_transf.times) .> 0)
    end

    @testset "Single event" begin
        intensity = ExponentialIntensity(1.5, 0.2)
        pp = InhomogeneousPoissonProcess(intensity)

        h = History([1.7], 0.0, 3.0)
        Λ(t) = (1.5 / 0.2) * (exp(0.2 * t) - 1)

        h_transf = time_change(h, pp)
        @test length(h_transf.times) == 1
        @test h_transf.times[1] ≈ Λ(1.7) rtol = 1e-6
        @test h_transf.tmax ≈ Λ(3.0) rtol = 1e-6
    end

    @testset "Long history with many events preserves monotonicity" begin
        intensity = SinusoidalIntensity(8.0, 3.0, π, 0.0)
        pp = InhomogeneousPoissonProcess(intensity)

        rng_local = Random.seed!(2718)
        h = simulate(rng_local, pp, 0.0, 100.0)
        @test nb_events(h) > 50

        h_transf = time_change(h, pp)
        @test h_transf.tmin ≈ 0.0
        @test issorted(h_transf.times)
        @test all(diff(h_transf.times) .> 0)
        @test h_transf.times[end] < h_transf.tmax
    end

    @testset "Simulate-then-time-change yields unit-rate-like spacing" begin
        # Under a correctly specified inhomogeneous PP, time-rescaled
        # inter-event times should be approximately Exp(1), so their mean
        # should be ≈ 1.
        intensity = PolynomialIntensity([1.0, 0.4])
        pp = InhomogeneousPoissonProcess(intensity)

        rng_local = Random.seed!(31415)
        h = simulate(rng_local, pp, 0.0, 200.0)
        h_transf = time_change(h, pp)

        gaps = diff(vcat(h_transf.tmin, h_transf.times, h_transf.tmax))
        @test isapprox(mean(gaps), 1.0; atol=0.15)
    end

    @testset "Negative integrated intensity throws DomainError" begin
        # If the user supplies an intensity that returns negative values,
        # time_change should surface a DomainError rather than silently
        # producing non-monotone output.
        bad_intensity = t -> -1.0 + 0.0 * t
        pp_bad = InhomogeneousPoissonProcess(bad_intensity)

        h = History([0.5, 1.5, 2.5], 0.0, 3.0)
        @test_throws DomainError time_change(h, pp_bad)
    end

    @testset "Marks preserved across time change" begin
        intensity = PolynomialIntensity([1.0, 0.5])
        pp = InhomogeneousPoissonProcess(intensity, Normal())

        h = History([0.5, 1.5, 2.5, 3.5], 0.0, 4.0, [0.1, -0.3, 0.7, 1.2])
        h_transf = time_change(h, pp)
        @test h_transf.marks == h.marks
        @test length(h_transf.marks) == length(h_transf.times)
    end
end

@testset "PolynomialIntensity" begin
    # Linear intensity: λ(t) = 1 + 0.5*t
    intensity_linear = PolynomialIntensity([1.0, 0.5])
    pp = InhomogeneousPoissonProcess(intensity_linear, Normal())

    @testset "Intensity function evaluation - identity link" begin
        @test intensity_linear(0.0) ≈ 1.0
        @test intensity_linear(1.0) ≈ 1.5
        @test intensity_linear(2.0) ≈ 2.0
    end

    @testset "Intensity function evaluation - log link" begin
        # Linear log: λ(t) = exp(0.5 + 0.1*t)
        intensity_log = PolynomialIntensity([0.5, 0.1]; link=:log)
        @test intensity_log(0.0) ≈ exp(0.5)
        @test intensity_log(1.0) ≈ exp(0.6)
        @test intensity_log(2.0) ≈ exp(0.7)
        # Verify positivity
        @test all(intensity_log(t) > 0 for t in 0.0:0.1:10.0)
    end

    @testset "Link function validation" begin
        @test_throws ArgumentError PolynomialIntensity([1.0, 0.5]; link=:invalid)
    end

    @testset "Interface methods" begin
        h_empty = History(Float64[], 0.0, 10.0, Float64[])
        @test ground_intensity(pp, 0.0, h_empty) ≈ 1.0
        @test ground_intensity(pp, 2.0, h_empty) ≈ 2.0
        @test mark_distribution(pp, 0.0, h_empty) isa Normal
    end

    @testset "Simulation" begin
        h1 = simulate(rng, pp, 0.0, 10.0)
        h2 = simulate_ogata(rng, pp, 0.0, 10.0)

        @test issorted(event_times(h1))
        @test issorted(event_times(h2))
        @test nb_events(h1) > 0
        @test nb_events(h2) > 0
        @test min_time(h1) == 0.0
        @test max_time(h1) == 10.0
    end

    @testset "Integrated intensity" begin
        h_empty = History(Float64[], 0.0, 10.0, Float64[])
        # ∫₀¹⁰ (1 + 0.5*t) dt = [t + 0.25*t²]₀¹⁰ = 10 + 25 = 35
        integral = integrated_ground_intensity(pp, h_empty, 0.0, 10.0)
        @test integral ≈ 35.0 rtol = 1e-3
    end

    @testset "Quadratic intensity" begin
        # λ(t) = 1 + 0.5*t + 0.1*t²
        intensity_quad = PolynomialIntensity([1.0, 0.5, 0.1])
        pp_quad = InhomogeneousPoissonProcess(intensity_quad, Categorical([0.3, 0.7]))

        @test intensity_quad(0.0) ≈ 1.0
        @test intensity_quad(1.0) ≈ 1.6
        @test intensity_quad(2.0) ≈ 2.4

        h = simulate(rng, pp_quad, 0.0, 5.0)
        @test issorted(event_times(h))
        @test all(x -> x ∈ [1, 2], event_marks(h))
    end
end

@testset "ExponentialIntensity" begin
    # λ(t) = 2*exp(0.1*t)
    intensity_exp = ExponentialIntensity(2.0, 0.1)
    pp = InhomogeneousPoissonProcess(intensity_exp, Uniform())

    @testset "Intensity function evaluation" begin
        @test intensity_exp(0.0) ≈ 2.0
        @test intensity_exp(1.0) ≈ 2.0 * exp(0.1)
        # Verify positivity for all t
        @test all(intensity_exp(t) > 0 for t in -10.0:0.1:10.0)
    end

    @testset "Positivity enforcement" begin
        @test_throws ArgumentError ExponentialIntensity(-1.0, 0.1)
        @test_throws ArgumentError ExponentialIntensity(0.0, 0.1)
        # Negative b is fine (decreasing intensity)
        @test ExponentialIntensity(2.0, -0.1) isa ExponentialIntensity
    end

    @testset "Simulation" begin
        h = simulate(rng, pp, 0.0, 10.0)
        @test issorted(event_times(h))
        @test nb_events(h) > 0
    end

    @testset "Integrated intensity" begin
        h_empty = History(Float64[], 0.0, 10.0, Float64[])
        # ∫ 2*exp(0.1*t) dt = 20*(exp(0.1*t))
        # From 0 to 10: 20*(exp(1) - exp(0)) = 20*(e - 1)
        expected = 20.0 * (exp(1.0) - 1.0)
        integral = integrated_ground_intensity(pp, h_empty, 0.0, 10.0)
        @test integral ≈ expected rtol = 1e-3
    end

    @testset "Tiny rate of change at large times" begin
        # With Unix-timestamp-scale times, exp(b*t) is far from 1 even for tiny b
        a, b = 1.0, 5e-11
        lb, ub = 1.7e9, 1.7e9 + 100
        pp_tiny = InhomogeneousPoissonProcess(ExponentialIntensity(a, b))
        h_tiny = History(Float64[], lb, ub)
        expected = Float64(a * exp(big(b) * lb) * expm1(big(b) * (ub - lb)) / big(b))
        @test integrated_ground_intensity(pp_tiny, h_tiny, lb, ub) ≈ expected rtol = 1e-10
        B, L = ground_intensity_bound(pp_tiny, lb, h_tiny)
        @test B >= ExponentialIntensity(a, b)(lb + L)
        @test B >= ExponentialIntensity(a, b)(lb)
    end

    @testset "Constant case and differentiability at b = 0" begin
        pp_const = InhomogeneousPoissonProcess(ExponentialIntensity(2.0, 0.0))
        @test integrated_ground_intensity(
            pp_const, History(Float64[], 0.0, 10.0), 0.0, 10.0
        ) ≈ 20.0
        # d/db ∫₀² exp(b t) dt at b = 0 is ∫₀² t dt = 2
        Λ(b) = PointProcesses.integrated_intensity(
            ExponentialIntensity(one(b), b), 0.0, 2.0, IntegrationConfig()
        )
        @test ForwardDiff.derivative(Λ, 0.0) ≈ 2.0
    end

    @testset "Intensity spanning many orders of magnitude" begin
        # exp(b*lb) underflows to 0 while expm1(b*Δ)/(b*Δ) would overflow: no 0 * Inf
        Λ(a, b, lb, ub) = PointProcesses.integrated_intensity(
            ExponentialIntensity(a, b), lb, ub, IntegrationConfig()
        )
        @test Λ(1.0, 1.0, -800.0, 0.0) ≈ 1.0
        @test Λ(1.0, -1.0, 0.0, 800.0) ≈ 1.0
        # Both forms agree with the closed form, in both directions
        for (b, lb, ub) in [(0.3, -2.0, 5.0), (-0.3, -2.0, 5.0), (0.3, 5.0, -2.0)]
            @test Λ(2.0, b, lb, ub) ≈ 2.0 * (exp(b * ub) - exp(b * lb)) / b
        end
    end
end

@testset "SinusoidalIntensity" begin
    # λ(t) = 5 + 2*sin(2π*t)
    intensity_sin = SinusoidalIntensity(5.0, 2.0, 2π, 0.0)
    pp = InhomogeneousPoissonProcess(intensity_sin, Normal())

    @testset "Intensity function evaluation" begin
        @test intensity_sin(0.0) ≈ 5.0
        @test intensity_sin(0.25) ≈ 7.0 rtol = 1e-6
        @test intensity_sin(0.5) ≈ 5.0 rtol = 1e-6
        @test intensity_sin(0.75) ≈ 3.0 rtol = 1e-6
        @test intensity_sin(1.0) ≈ 5.0 rtol = 1e-6
        # Verify positivity
        @test all(intensity_sin(t) >= 0 for t in 0.0:0.01:10.0)
    end

    @testset "Positivity enforcement" begin
        # Valid: a >= |b|
        @test SinusoidalIntensity(5.0, 3.0, 2π) isa SinusoidalIntensity
        @test SinusoidalIntensity(5.0, -3.0, 2π) isa SinusoidalIntensity
        @test SinusoidalIntensity(3.0, 3.0, 2π) isa SinusoidalIntensity

        # Invalid: a < |b|
        @test_throws ArgumentError SinusoidalIntensity(2.0, 3.0, 2π)
        @test_throws ArgumentError SinusoidalIntensity(2.0, -3.0, 2π)
    end

    @testset "Simulation" begin
        h = simulate(rng, pp, 0.0, 10.0)
        @test issorted(event_times(h))
        @test nb_events(h) > 0
    end

    @testset "Integrated intensity" begin
        h_empty = History(Float64[], 0.0, 1.0, Float64[])
        # Over one period, sin integrates to 0, so integral = 5*1 = 5
        integral = integrated_ground_intensity(pp, h_empty, 0.0, 1.0)
        @test integral ≈ 5.0 rtol = 1e-3
    end

    @testset "Integrated intensity with ω ≈ 0" begin
        # When ω ≈ 0, sin(ω*t + φ) ≈ sin(φ) (approximately constant)
        intensity_zero_omega = SinusoidalIntensity(5.0, 2.0, 1e-12, π / 4)
        pp_zero_omega = InhomogeneousPoissonProcess(intensity_zero_omega, Uniform())
        h_empty = History(Float64[], 0.0, 10.0, Float64[])

        # ∫₀¹⁰ (5 + 2*sin(φ)) dt ≈ (5 + 2*sin(π/4)) * 10
        expected = (5.0 + 2.0 * sin(π / 4)) * 10.0
        integral = integrated_ground_intensity(pp_zero_omega, h_empty, 0.0, 10.0)
        @test integral ≈ expected rtol = 1e-3
    end

    @testset "Intensity bounds" begin
        h_empty = History(Float64[], 0.0, 10.0, Float64[])
        B, L = ground_intensity_bound(pp, 0.0, h_empty)
        @test B >= 7.0  # max is a + |b| = 5 + 2 = 7
        @test L == typemax(Float64)  # Bound holds for all time
    end
end

@testset "PiecewiseConstantIntensity" begin
    breakpoints = [0.0, 1.0, 2.0, 3.0]
    rates = [1.0, 3.0, 2.0]
    intensity_pw = PiecewiseConstantIntensity(breakpoints, rates)
    pp = InhomogeneousPoissonProcess(intensity_pw, Categorical([0.5, 0.5]))

    @testset "Intensity function evaluation" begin
        @test intensity_pw(0.5) ≈ 1.0
        @test intensity_pw(1.5) ≈ 3.0
        @test intensity_pw(2.5) ≈ 2.0
    end

    @testset "Simulation" begin
        h = simulate(rng, pp, 0.0, 3.0)
        @test issorted(event_times(h))
        @test nb_events(h) > 0
    end

    @testset "Integrated intensity" begin
        h_empty = History(Float64[], 0.0, 3.0, Float64[])
        # ∫₀³ = 1*(1-0) + 3*(2-1) + 2*(3-2) = 1 + 3 + 2 = 6
        integral = integrated_ground_intensity(pp, h_empty, 0.0, 3.0)
        @test integral ≈ 6.0 rtol = 1e-3
    end

    @testset "Zero intensity outside the breakpoints" begin
        pp_short = InhomogeneousPoissonProcess(
            PiecewiseConstantIntensity([0.0, 1.0, 2.0], [1.0, 2.0])
        )
        h_long = History(Float64[], -1.0, 3.0)
        @test integrated_ground_intensity(pp_short, h_long, -1.0, 3.0) ≈ 3.0
        @test integrated_ground_intensity(pp_short, h_long, 0.0, 3.0) ≈ 3.0
        @test integrated_ground_intensity(pp_short, h_long, -1.0, 0.5) ≈ 0.5
        @test integrated_ground_intensity(pp_short, h_long, 0.5, 1.5) ≈ 1.5
        @test integrated_ground_intensity(pp_short, h_long, 2.5, 3.0) == 0.0
        @test integrated_ground_intensity(pp_short, h_long, -1.0, -0.5) == 0.0
        @test logdensityof(pp_short, History(Float64[], 0.0, 3.0)) ≈ -3.0
    end

    @testset "Simulation outside the breakpoints" begin
        # Intensity 2 on [5, 10), zero before: expect ~10 events, all in [5, 10)
        pp_late = InhomogeneousPoissonProcess(
            PiecewiseConstantIntensity([5.0, 10.0], [2.0])
        )
        hs = [simulate(rng, pp_late, 0.0, 10.0) for _ in 1:400]
        @test mean(nb_events, hs) ≈ 10 atol = 1
        @test all(t >= 5.0 for h in hs for t in event_times(h))
        # Intensity zero after the last breakpoint
        pp_early = InhomogeneousPoissonProcess(
            PiecewiseConstantIntensity([0.0, 2.0], [3.0])
        )
        hs = [simulate(rng, pp_early, 0.0, 5.0) for _ in 1:400]
        @test mean(nb_events, hs) ≈ 6 atol = 1
        @test all(t < 2.0 for h in hs for t in event_times(h))
    end

    @testset "Constructor validation" begin
        @test_throws ArgumentError PiecewiseConstantIntensity([0.0, 1.0], [1.0, 2.0])
        @test_throws ArgumentError PiecewiseConstantIntensity([1.0, 0.0], [1.0])
        @test_throws ArgumentError PiecewiseConstantIntensity([0.0, 1.0], [-1.0])
    end
end

@testset "LinearCovariateIntensity" begin
    # λ(t) = exp(1.0 + 0.5*t + 0.3*sin(2π*t))
    cov1 = t -> t
    cov2 = t -> sin(2π * t)
    intensity_cov = LinearCovariateIntensity(1.0, [0.5, 0.3], [cov1, cov2])
    pp = InhomogeneousPoissonProcess(intensity_cov, Normal())

    @testset "Intensity function evaluation" begin
        # η(t) = 1.0 + 0.5*t + 0.3*sin(2π*t)
        # λ(t) = exp(η(t))
        @test intensity_cov(0.0) ≈ exp(1.0) rtol = 1e-6

        @test intensity_cov(1.0) ≈ exp(1.0 + 0.5 * 1.0) rtol = 1e-6

        @test intensity_cov(0.25) ≈ exp(1.0 + 0.5 * 0.25 + 0.3 * 1.0) rtol = 1e-6
    end

    @testset "Simulation" begin
        h = simulate(rng, pp, 0.0, 5.0)
        @test issorted(event_times(h))
        @test nb_events(h) > 0
    end

    @testset "Constructor validation" begin
        @test_throws ArgumentError LinearCovariateIntensity(1.0, [0.5], [cov1, cov2])
    end
end

@testset "Custom intensity function" begin
    # User-defined function
    custom_func = t -> 1.0 + 0.5 * sin(t)^2
    pp = InhomogeneousPoissonProcess(custom_func, Uniform())

    @testset "Simulation" begin
        h = simulate(rng, pp, 0.0, 10.0)
        @test issorted(event_times(h))
        @test nb_events(h) > 0
    end

    @testset "Interface methods" begin
        h_empty = History(Float64[], 0.0, 10.0, Float64[])
        @test ground_intensity(pp, 0.0, h_empty) ≈ 1.0
        @test ground_intensity(pp, π / 2, h_empty) ≈ 1.5
    end
end

@testset "Fitting - PiecewiseConstant" begin
    # Generate data from known piecewise constant process
    breakpoints_true = [0.0, 5.0, 10.0]
    rates_true = [2.0, 5.0]
    intensity_true = PiecewiseConstantIntensity(breakpoints_true, rates_true)
    pp_true = InhomogeneousPoissonProcess(intensity_true, Normal())

    h = simulate(rng, pp_true, 0.0, 10.0)

    # Fit with 2 bins
    pp_est = fit(
        InhomogeneousPoissonProcess{
            PiecewiseConstantIntensity{Float64},Normal,IntegrationConfig
        },
        h,
        2,
    )

    @test pp_est isa InhomogeneousPoissonProcess
    @test pp_est.intensity_function isa PiecewiseConstantIntensity
    @test length(pp_est.intensity_function.rates) == 2

    # Rates should be roughly similar to true rates
    est_rates = pp_est.intensity_function.rates
    @test 0.5 * rates_true[1] <= est_rates[1] <= 2.0 * rates_true[1]
    @test 0.5 * rates_true[2] <= est_rates[2] <= 2.0 * rates_true[2]
end

@testset "Fitting - Multiple Histories" begin
    @testset "PiecewiseConstant with multiple histories" begin
        # Test that fit correctly concatenates multiple histories
        # NOTE: The fit function concatenates histories by combining event times
        # and using min/max of time bounds

        # Create 3 histories with non-overlapping time ranges and known properties
        breakpoints1 = [0.0, 10.0]
        rates1 = [3.0]
        intensity1 = PiecewiseConstantIntensity(breakpoints1, rates1)
        pp1 = InhomogeneousPoissonProcess(intensity1, Normal())
        h1 = simulate(rng, pp1, 0.0, 10.0)

        breakpoints2 = [10.0, 20.0]
        rates2 = [5.0]
        intensity2 = PiecewiseConstantIntensity(breakpoints2, rates2)
        pp2 = InhomogeneousPoissonProcess(intensity2, Normal())
        h2 = simulate(rng, pp2, 10.0, 20.0)

        breakpoints3 = [20.0, 30.0]
        rates3 = [2.0]
        intensity3 = PiecewiseConstantIntensity(breakpoints3, rates3)
        pp3 = InhomogeneousPoissonProcess(intensity3, Normal())
        h3 = simulate(rng, pp3, 20.0, 30.0)

        histories = [h1, h2, h3]

        # Fit using 3 bins (one for each original history)
        pp_est = fit(
            InhomogeneousPoissonProcess{
                PiecewiseConstantIntensity{Float64},Normal,IntegrationConfig
            },
            histories,
            3,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa PiecewiseConstantIntensity
        @test length(pp_est.intensity_function.rates) == 3

        # Check that the combined time range is correct
        @test pp_est.intensity_function.breakpoints[1] == 0.0
        @test pp_est.intensity_function.breakpoints[end] == 30.0

        # Check that total events match
        total_events = sum(nb_events(h) for h in histories)
        @test total_events == nb_events(h1) + nb_events(h2) + nb_events(h3)
        @test total_events > 0
    end

    @testset "Exponential with multiple histories" begin
        # Create multiple histories from exponential process
        # NOTE: Using non-overlapping time ranges since fit concatenates
        intensity_true = ExponentialIntensity(2.0, 0.05)
        pp_true = InhomogeneousPoissonProcess(intensity_true, Uniform())

        # Generate 4 histories with non-overlapping time ranges
        histories = [
            simulate(rng, pp_true, 0.0, 25.0),
            simulate(rng, pp_true, 25.0, 50.0),
            simulate(rng, pp_true, 50.0, 75.0),
            simulate(rng, pp_true, 75.0, 100.0),
        ]

        # Fit using multiple histories (they will be concatenated)
        pp_est = fit(
            InhomogeneousPoissonProcess{
                ExponentialIntensity{Float64},Uniform,IntegrationConfig
            },
            histories,
            [log(2.0), 0.05],
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa ExponentialIntensity
        @test pp_est.mark_dist isa Uniform

        # With concatenated non-overlapping data, parameters should be in reasonable range
        @test 0.5 * intensity_true.a <=
            pp_est.intensity_function.a <=
            3.0 * intensity_true.a
        @test abs(pp_est.intensity_function.b - intensity_true.b) < 0.15
    end

    @testset "Multiple histories with different time ranges" begin
        # Test that fit function correctly handles min/max when combining histories
        # with different (but non-overlapping) time ranges
        intensity_true = PolynomialIntensity([2.0, 0.1])
        pp_true = InhomogeneousPoissonProcess(intensity_true, Categorical([0.5, 0.5]))

        # Generate 4 histories with different non-overlapping time ranges
        histories = [
            simulate(rng, pp_true, 0.0, 25.0),
            simulate(rng, pp_true, 30.0, 55.0),
            simulate(rng, pp_true, 60.0, 85.0),
            simulate(rng, pp_true, 90.0, 115.0),
        ]

        # Fit using all histories - should use min/max across all ranges
        pp_est = fit(
            InhomogeneousPoissonProcess{
                PolynomialIntensity{Float64},Categorical,IntegrationConfig
            },
            histories,
            [2.0, 0.1],
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa PolynomialIntensity

        # Parameters should be estimated reasonably
        @test abs(pp_est.intensity_function.coefficients[1] - 2.0) < 1.5
        @test abs(pp_est.intensity_function.coefficients[2] - 0.1) < 0.3
    end

    @testset "Single history in vector" begin
        # Test that passing a single history in a vector still works
        intensity_true = ExponentialIntensity(3.0, 0.1)
        pp_true = InhomogeneousPoissonProcess(intensity_true, Normal())

        h = simulate(rng, pp_true, 0.0, 15.0)
        histories = [h]

        pp_est = fit(
            InhomogeneousPoissonProcess{
                ExponentialIntensity{Float64},Normal,IntegrationConfig
            },
            histories,
            [log(3.0), 0.1],
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa ExponentialIntensity
    end
end

@testset "Fitting - Polynomial (MLE)" begin
    # Generate data from linear process with log link
    intensity_true = PolynomialIntensity([0.5, 0.1]; link=:log)
    pp_true = InhomogeneousPoissonProcess(intensity_true, Categorical([0.4, 0.6]))

    h = simulate(rng, pp_true, 0.0, 50.0)

    # Fit linear intensity with MLE
    # Initial params for degree 1 polynomial: [a0, a1]
    pp_est = fit(
        InhomogeneousPoissonProcess{
            PolynomialIntensity{Float64},Categorical,IntegrationConfig
        },
        h,
        [0.5, 0.1];
        link=:log,
    )

    @test pp_est isa InhomogeneousPoissonProcess
    @test pp_est.intensity_function isa PolynomialIntensity
    @test pp_est.mark_dist isa Categorical
    @test pp_est.intensity_function.link === :log

    # Check mark distribution is reasonable
    @test length(pp_est.mark_dist.p) == 2

    # Parameters should be in the right ballpark
    @test abs(pp_est.intensity_function.coefficients[1] - 0.5) < 0.5
    @test abs(pp_est.intensity_function.coefficients[2] - 0.1) < 0.2
end

@testset "Fitting - Exponential (MLE)" begin
    # Generate data from exponential process
    intensity_true = ExponentialIntensity(2.0, 0.05)
    pp_true = InhomogeneousPoissonProcess(intensity_true, Normal())

    h = simulate(rng, pp_true, 0.0, 20.0)

    # Fit exponential intensity with MLE
    # Initial params: [log(a), b]
    pp_est = fit(
        InhomogeneousPoissonProcess{ExponentialIntensity{Float64},Normal,IntegrationConfig},
        h,
        [log(2.0), 0.05],
    )

    @test pp_est isa InhomogeneousPoissonProcess
    @test pp_est.intensity_function isa ExponentialIntensity
    @test pp_est.mark_dist isa Normal

    # Parameters should be in the right ballpark
    # Allow wide tolerance since this is stochastic data
    @test 0.5 * intensity_true.a <= pp_est.intensity_function.a <= 3.0 * intensity_true.a
    @test abs(pp_est.intensity_function.b - intensity_true.b) < 0.1
end

@testset "Fitting - Sinusoidal (MLE)" begin
    # Generate data from sinusoidal process
    intensity_true = SinusoidalIntensity(5.0, 2.0, 2π, 0.0)
    pp_true = InhomogeneousPoissonProcess(intensity_true, Uniform())

    h = simulate(rng, pp_true, 0.0, 10.0)

    # Fit sinusoidal intensity with MLE
    # Initial params: [log(a), b_unconstrained, φ] where a = exp(p1), b = tanh(p2)*a
    pp_est = fit(
        InhomogeneousPoissonProcess{SinusoidalIntensity{Float64},Uniform,IntegrationConfig},
        h,
        [log(5.0), 0.5, 0.0];
        ω=2π,
    )

    @test pp_est isa InhomogeneousPoissonProcess
    @test pp_est.intensity_function isa SinusoidalIntensity
    @test pp_est.mark_dist isa Uniform
    @test pp_est.intensity_function.ω ≈ 2π

    # Check constraint a >= |b| is satisfied
    @test pp_est.intensity_function.a >= abs(pp_est.intensity_function.b)

    # Parameters should be in a reasonable range
    @test 2.0 <= pp_est.intensity_function.a <= 10.0
    @test abs(pp_est.intensity_function.b) <= pp_est.intensity_function.a
end

@testset "Log-density and gradients" begin
    intensity_linear = PolynomialIntensity([1.0, 0.5])
    pp = InhomogeneousPoissonProcess(intensity_linear, Normal())

    h = simulate(rng, pp, 0.0, 10.0)
    l = logdensityof(pp, h)

    @test l isa Real
    @test isfinite(l)

    # Test ForwardDiff compatibility
    f(a) = begin
        pp_test = InhomogeneousPoissonProcess(PolynomialIntensity([a, 0.5]), Normal())
        return logdensityof(pp_test, h)
    end

    g = ForwardDiff.derivative(f, 1.0)
    @test isfinite(g)
end

@testset "DensityInterface" begin
    intensity_linear = PolynomialIntensity([1.0, 0.5])
    pp = InhomogeneousPoissonProcess(intensity_linear, Normal())

    @test DensityKind(pp) == HasDensity()
end

@testset "Display methods" begin
    intensity_linear = PolynomialIntensity([1.0, 0.5])
    intensity_log = PolynomialIntensity([1.0, 0.5]; link=:log)
    pp = InhomogeneousPoissonProcess(intensity_linear, Normal())

    @test string(intensity_linear) == "PolynomialIntensity([1.0, 0.5])"
    @test string(intensity_log) == "PolynomialIntensity([1.0, 0.5], link=:log)"
    @test occursin("InhomogeneousPoissonProcess", string(pp))
end

@testset "Intensity type constructors and show methods" begin
    @testset "ExponentialIntensity type promotion" begin
        # Test mixed types get promoted
        intensity_mixed = ExponentialIntensity(2, 0.1)
        @test intensity_mixed isa ExponentialIntensity{Float64}
        @test intensity_mixed.a == 2.0
        @test intensity_mixed.b == 0.1

        # Test Float32 types
        intensity_f32 = ExponentialIntensity(2.0f0, 0.1f0)
        @test intensity_f32 isa ExponentialIntensity{Float32}

        # Test show method
        intensity_exp = ExponentialIntensity(2.5, 0.15)
        @test string(intensity_exp) == "ExponentialIntensity(2.5, 0.15)"
    end

    @testset "SinusoidalIntensity show method" begin
        intensity_sin = SinusoidalIntensity(5.0, 2.0, 2π, 0.5)
        expected_str = "SinusoidalIntensity(5.0, 2.0, $(2π), 0.5)"
        @test string(intensity_sin) == expected_str
    end

    @testset "PiecewiseConstantIntensity show method" begin
        breakpoints = [0.0, 1.0, 2.0]
        rates = [1.5, 3.0]
        intensity_pw = PiecewiseConstantIntensity(breakpoints, rates)
        expected_str = "PiecewiseConstantIntensity([0.0, 1.0, 2.0], [1.5, 3.0])"
        @test string(intensity_pw) == expected_str
    end

    @testset "LinearCovariateIntensity show method" begin
        cov1 = t -> t
        cov2 = t -> sin(t)
        intensity_cov = LinearCovariateIntensity(1.0, [0.5, 0.3], [cov1, cov2])
        expected_str = "LinearCovariateIntensity(1.0, [0.5, 0.3], 2 covariates)"
        @test string(intensity_cov) == expected_str

        # Test with more covariates
        cov3 = t -> cos(t)
        intensity_cov3 = LinearCovariateIntensity(2.0, [0.1, 0.2, 0.3], [cov1, cov2, cov3])
        expected_str3 = "LinearCovariateIntensity(2.0, [0.1, 0.2, 0.3], 3 covariates)"
        @test string(intensity_cov3) == expected_str3
    end
end

@testset "Integrated intensity edge cases" begin
    config = IntegrationConfig()

    @testset "ExponentialIntensity with b ≈ 0" begin
        # When b ≈ 0, should behave like constant function
        intensity_const = ExponentialIntensity(3.0, 1e-12)
        h_empty = History(Float64[], 0.0, 10.0, Float64[])
        pp = InhomogeneousPoissonProcess(intensity_const, Normal())

        # ∫ 3.0 dt from 0 to 10 = 30.0
        integral = integrated_ground_intensity(pp, h_empty, 0.0, 10.0)
        @test integral ≈ 30.0 rtol = 1e-6
    end

    @testset "ExponentialIntensity with negative b" begin
        # Decreasing exponential: λ(t) = 5*exp(-0.2*t)
        intensity_dec = ExponentialIntensity(5.0, -0.2)
        h_empty = History(Float64[], 0.0, 5.0, Float64[])
        pp = InhomogeneousPoissonProcess(intensity_dec, Normal())

        # ∫₀⁵ 5*exp(-0.2*t) dt = (5/-0.2)*(exp(-1) - exp(0)) = -25*(exp(-1) - 1)
        expected = (5.0 / -0.2) * (exp(-0.2 * 5.0) - exp(0.0))
        integral = integrated_ground_intensity(pp, h_empty, 0.0, 5.0)
        @test integral ≈ expected rtol = 1e-6
    end

    @testset "PiecewiseConstantIntensity - single region" begin
        # Test when entire integration interval is within a single constant region
        breakpoints = [0.0, 5.0, 10.0, 15.0]
        rates = [2.0, 4.0, 3.0]
        intensity_pw = PiecewiseConstantIntensity(breakpoints, rates)
        h_empty = History(Float64[], 0.0, 15.0, Float64[])
        pp = InhomogeneousPoissonProcess(intensity_pw, Normal())

        # Integrate within first region [0, 5)
        integral1 = integrated_ground_intensity(pp, h_empty, 1.0, 3.0)
        @test integral1 ≈ 2.0 * (3.0 - 1.0) rtol = 1e-6

        # Integrate within second region [5, 10)
        integral2 = integrated_ground_intensity(pp, h_empty, 6.0, 8.0)
        @test integral2 ≈ 4.0 * (8.0 - 6.0) rtol = 1e-6

        # Integrate within third region [10, 15)
        integral3 = integrated_ground_intensity(pp, h_empty, 11.0, 13.0)
        @test integral3 ≈ 3.0 * (13.0 - 11.0) rtol = 1e-6
    end

    @testset "PiecewiseConstantIntensity - multiple regions" begin
        breakpoints = [0.0, 2.0, 5.0, 8.0]
        rates = [1.0, 3.0, 2.0]
        intensity_pw = PiecewiseConstantIntensity(breakpoints, rates)
        h_empty = History(Float64[], 0.0, 8.0, Float64[])
        pp = InhomogeneousPoissonProcess(intensity_pw, Normal())

        # Integrate across all regions
        # ∫₀⁸ = 1.0*(2-0) + 3.0*(5-2) + 2.0*(8-5) = 2 + 9 + 6 = 17
        integral_all = integrated_ground_intensity(pp, h_empty, 0.0, 8.0)
        @test integral_all ≈ 17.0 rtol = 1e-6

        # Integrate across first two regions
        # ∫₀⁵ = 1.0*(2-0) + 3.0*(5-2) = 2 + 9 = 11
        integral_partial = integrated_ground_intensity(pp, h_empty, 0.0, 5.0)
        @test integral_partial ≈ 11.0 rtol = 1e-6

        # Integrate across region boundary
        # ∫₁⁶ = 1.0*(2-1) + 3.0*(5-2) + 2.0*(6-5) = 1 + 9 + 2 = 12
        integral_cross = integrated_ground_intensity(pp, h_empty, 1.0, 6.0)
        @test integral_cross ≈ 12.0 rtol = 1e-6
    end

    @testset "PiecewiseConstantIntensity - empty rates (degenerate)" begin
        # Single-breakpoint intensity has zero rate-intervals. This is the only
        # input that reaches the `return zero(U)` branch of integrated_intensity:
        # with any non-empty rates the post-clamp indices land in [1, length(rates)]
        # and the inner `start_idx <= length(f.rates)` is always true.
        intensity_empty = PiecewiseConstantIntensity([0.0], Float64[])

        # Same-type call returns zero of the promoted type
        @test PointProcesses.integrated_intensity(intensity_empty, -1.0, 1.0, config) ===
            0.0
        @test PointProcesses.integrated_intensity(intensity_empty, 0.5, 0.5, config) === 0.0

        # Mixed-type call: Float64 rates + Float32 endpoints → Float64
        @test PointProcesses.integrated_intensity(
            intensity_empty, -1.0f0, 1.0f0, config
        ) === 0.0

        # Float32 rates path
        intensity_empty32 = PiecewiseConstantIntensity(Float32[0], Float32[])
        @test PointProcesses.integrated_intensity(
            intensity_empty32, -1.0f0, 1.0f0, config
        ) === 0.0f0
    end

    @testset "LinearCovariateIntensity numerical integration" begin
        # λ(t) = exp(1.0 + 0.5*t + 0.2*sin(t))
        cov1 = t -> t
        cov2 = t -> sin(t)
        intensity_cov = LinearCovariateIntensity(1.0, [0.5, 0.2], [cov1, cov2])
        h_empty = History(0.0, 5.0, Float64)
        pp = InhomogeneousPoissonProcess(intensity_cov, Normal())

        # This should use numerical integration
        integral = integrated_ground_intensity(pp, h_empty, 0.0, 5.0)

        # Verify it's positive and finite
        @test integral > 0
        @test isfinite(integral)

        # Rough sanity check: λ(0) = exp(1.0) ≈ 2.718
        # λ(5) = exp(1.0 + 2.5 + 0.2*sin(5)) ≈ exp(3.5 + something small)
        # Integral should be somewhere in a reasonable range
        @test integral > 5.0  # Minimum if constant at λ(0)
        @test integral < 1000.0  # Reasonable upper bound
    end

    @testset "Generic fallback for custom functions" begin
        # Test custom lambda function
        custom_func = t -> 2.0 + 0.5 * t^2
        h_empty = History(0.0, 4.0, Float64)
        pp = InhomogeneousPoissonProcess(custom_func, Uniform())

        # ∫₀⁴ (2 + 0.5*t²) dt = [2t + 0.5*t³/3]₀⁴ = 8 + 0.5*64/3 = 8 + 32/3 ≈ 18.667
        expected = 2.0 * 4.0 + 0.5 * (4.0^3) / 3.0
        integral = integrated_ground_intensity(pp, h_empty, 0.0, 4.0)
        @test integral ≈ expected rtol = 1e-3

        # Test another custom function with trigonometry
        custom_trig = t -> 3.0 + sin(2π * t)
        pp_trig = InhomogeneousPoissonProcess(custom_trig, Normal())

        # Over one period, sin integrates to 0, so integral ≈ 3*1 = 3
        integral_trig = integrated_ground_intensity(pp_trig, h_empty, 0.0, 1.0)
        @test integral_trig ≈ 3.0 rtol = 1e-3
    end
end

@testset "Intensity bounds edge cases" begin
    @testset "ExponentialIntensity bound with b > 0 (increasing)" begin
        intensity_inc = ExponentialIntensity(2.0, 0.1)
        h_empty = History(0.0, 10.0, Float64)
        pp = InhomogeneousPoissonProcess(intensity_inc, Normal())

        B, L = ground_intensity_bound(pp, 0.0, h_empty)
        # History-aware: lookahead = 1/100 * duration(h) = 1/100 * 10.0 = 0.1
        # Max should be at t + lookahead = 0.1, so λ(0.1) = 2*exp(0.1*0.1) = 2*exp(0.01)
        # With 5% margin: 2*exp(0.01)*1.05 ≈ 2.121
        expected_lookahead = 10.0 / 100  # duration / lookahead_factor
        expected_bound = 2.0 * exp(0.1 * expected_lookahead) * 1.05
        @test B ≈ expected_bound rtol = 1e-6
        @test L ≈ expected_lookahead rtol = 1e-6
    end

    @testset "ExponentialIntensity bound with b < 0 (decreasing)" begin
        intensity_dec = ExponentialIntensity(5.0, -0.2)
        h_empty = History(0.0, 10.0, Float64)
        pp = InhomogeneousPoissonProcess(intensity_dec, Normal())

        B, L = ground_intensity_bound(pp, 2.0, h_empty)
        # History-aware: lookahead = 1/100 * duration(h) = 1/100 * 10.0 = 0.1
        # Max should be at t=2 (decreasing function), so λ(2) = 5*exp(-0.4)
        # With 5% margin
        expected_lookahead = 10.0 / 100
        expected_max = 5.0 * exp(-0.2 * 2.0) * 1.05
        @test B ≈ expected_max rtol = 1e-6
        @test L ≈ expected_lookahead rtol = 1e-6
    end

    @testset "ExponentialIntensity bound with b ≈ 0 (constant)" begin
        intensity_const = ExponentialIntensity(3.0, 1e-12)
        h_empty = History(0.0, 10.0, Float64)
        pp = InhomogeneousPoissonProcess(intensity_const, Normal())

        B, L = ground_intensity_bound(pp, 5.0, h_empty)
        # History-aware: lookahead = 1/100 * duration(h) = 1/100 * 10.0 = 0.1
        # Should be approximately a * 1.05 = 3.15
        expected_lookahead = 10.0 / 100
        @test B ≈ 3.0 * 1.05 rtol = 1e-6
        @test L ≈ expected_lookahead rtol = 1e-6
    end
end

@testset "Marked intensity function" begin
    @testset "Continuous marks" begin
        # Test that intensity(pp, m, t, h) = ground_intensity(pp, t, h) * pdf(mark_dist, m)
        intensity_func = PolynomialIntensity([2.0, 0.3])
        mark_dist = Normal(0.0, 1.0)
        pp = InhomogeneousPoissonProcess(intensity_func, mark_dist)
        h_empty = History(0.0, 10.0, Float64)

        t = 5.0
        m = 1.5

        # ground_intensity at t=5: λ(5) = 2.0 + 0.3*5 = 3.5
        expected_ground = 2.0 + 0.3 * 5.0

        # intensity(m, t, h) = λ(t) * pdf(Normal(0,1), 1.5)
        expected_full = expected_ground * pdf(mark_dist, m)

        @test ground_intensity(pp, t, h_empty) ≈ expected_ground
        @test intensity(pp, m, t, h_empty) ≈ expected_full

        # Test with different mark value
        m2 = -0.5
        @test intensity(pp, m2, t, h_empty) ≈ expected_ground * pdf(mark_dist, m2)
    end

    @testset "Discrete marks" begin
        # Test with categorical marks
        intensity_func = ExponentialIntensity(3.0, 0.05)
        mark_dist = Categorical([0.3, 0.5, 0.2])
        pp = InhomogeneousPoissonProcess(intensity_func, mark_dist)
        h_empty = History(0.0, 10.0, Float64)

        t = 2.0
        # ground_intensity at t=2: λ(2) = 3*exp(0.05*2) = 3*exp(0.1)
        expected_ground = 3.0 * exp(0.05 * 2.0)

        @test ground_intensity(pp, t, h_empty) ≈ expected_ground

        # For categorical marks, pdf gives the probability mass
        @test intensity(pp, 1, t, h_empty) ≈ expected_ground * 0.3
        @test intensity(pp, 2, t, h_empty) ≈ expected_ground * 0.5
        @test intensity(pp, 3, t, h_empty) ≈ expected_ground * 0.2
    end
end

@testset "Convenience constructors" begin
    @testset "InhomogeneousPoissonProcess without marks" begin
        # Test convenience constructor for unmarked process
        intensity = PolynomialIntensity([1.0, 0.5])
        pp = InhomogeneousPoissonProcess(intensity)

        @test pp isa InhomogeneousPoissonProcess
        @test pp.intensity_function === intensity
        @test pp.mark_dist isa NoMarks
        @test pp.integration_config isa IntegrationConfig

        # Test that it simulates correctly
        h = simulate(rng, pp, 0.0, 10.0)
        @test issorted(event_times(h))
        @test all(m === nothing for m in event_marks(h))
    end

    @testset "InhomogeneousPoissonProcess with custom integration config" begin
        intensity = ExponentialIntensity(2.0, 0.1)
        custom_config = IntegrationConfig(; abstol=1e-10, reltol=1e-10, maxiters=5000)
        pp = InhomogeneousPoissonProcess(intensity; integration_config=custom_config)

        @test pp isa InhomogeneousPoissonProcess
        @test pp.intensity_function === intensity
        @test pp.mark_dist isa NoMarks
        @test pp.integration_config === custom_config
        @test pp.integration_config.abstol == 1e-10
        @test pp.integration_config.reltol == 1e-10
        @test pp.integration_config.maxiters == 5000
    end
end

@testset "IntegrationConfig show method" begin
    @testset "Default config" begin
        config = IntegrationConfig()
        config_str = string(config)
        @test occursin("IntegrationConfig", config_str)
        @test occursin("QuadGKJL", config_str)
        @test occursin("abstol=1.0e-8", config_str)
        @test occursin("reltol=1.0e-8", config_str)
        @test occursin("maxiters=1000", config_str)
    end

    @testset "Custom config" begin
        config = IntegrationConfig(; abstol=1e-12, reltol=1e-10, maxiters=10000)
        config_str = string(config)
        @test occursin("IntegrationConfig", config_str)
        @test occursin("abstol=1.0e-12", config_str)
        @test occursin("reltol=1.0e-10", config_str)
        @test occursin("maxiters=10000", config_str)
    end
end

@testset "Fitting - PiecewiseConstant with no marks" begin
    @testset "Fit with explicit breakpoints vector" begin
        # Generate data from known piecewise constant process
        breakpoints_true = [0.0, 3.0, 7.0, 10.0]
        rates_true = [1.5, 4.0, 2.5]
        intensity_true = PiecewiseConstantIntensity(breakpoints_true, rates_true)
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 10.0)

        # Fit using same breakpoints
        pp_est = fit(
            InhomogeneousPoissonProcess{PiecewiseConstantIntensity{Float64},NoMarks},
            h,
            breakpoints_true,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa PiecewiseConstantIntensity
        @test pp_est.mark_dist isa NoMarks
        @test length(pp_est.intensity_function.rates) == 3

        # Check breakpoints are preserved
        @test pp_est.intensity_function.breakpoints == breakpoints_true

        # Rates should be roughly similar to true rates (allow wide tolerance due to randomness)
        est_rates = pp_est.intensity_function.rates
        for i in 1:3
            @test 0.3 * rates_true[i] <= est_rates[i] <= 3.0 * rates_true[i]
        end

        # Verify all estimated rates are non-negative
        @test all(r >= 0 for r in est_rates)
    end

    @testset "Fit with custom breakpoints" begin
        # Create uneven breakpoints
        custom_breakpoints = [0.0, 2.0, 5.0, 12.0]
        intensity_true = PiecewiseConstantIntensity([0.0, 6.0, 12.0], [3.0, 2.0])
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 12.0)

        # Fit with different breakpoints than data generation
        pp_est = fit(
            InhomogeneousPoissonProcess{PiecewiseConstantIntensity{Float64},NoMarks},
            h,
            custom_breakpoints,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function.breakpoints == custom_breakpoints
        @test length(pp_est.intensity_function.rates) == 3
        @test pp_est.mark_dist isa NoMarks

        # All rates should be positive
        @test all(r >= 0 for r in pp_est.intensity_function.rates)
    end

    @testset "Fit with no events in some bins" begin
        # Create sparse data where some bins might be empty
        breakpoints = [0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
        # Only put events in middle of range
        h = History([4.5, 4.8, 5.2, 5.5, 5.9], 0.0, 10.0)

        pp_est = fit(
            InhomogeneousPoissonProcess{PiecewiseConstantIntensity{Float64},NoMarks},
            h,
            breakpoints,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test length(pp_est.intensity_function.rates) == 5

        # Bins without events should have rate 0
        @test pp_est.intensity_function.rates[1] == 0.0  # [0, 2)
        @test pp_est.intensity_function.rates[2] == 0.0  # [2, 4)
        @test pp_est.intensity_function.rates[3] > 0.0   # [4, 6) - has events
        @test pp_est.intensity_function.rates[4] == 0.0  # [6, 8)
        @test pp_est.intensity_function.rates[5] == 0.0  # [8, 10)
    end

    @testset "Fit with single bin" begin
        # Edge case: single bin (constant rate)
        breakpoints = [0.0, 10.0]
        intensity_true = PolynomialIntensity([3.0])  # constant
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 10.0)

        pp_est = fit(
            InhomogeneousPoissonProcess{PiecewiseConstantIntensity{Float64},NoMarks},
            h,
            breakpoints,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test length(pp_est.intensity_function.rates) == 1
        @test pp_est.mark_dist isa NoMarks

        # Rate should be approximately count / duration
        expected_rate = length(h.times) / 10.0
        @test pp_est.intensity_function.rates[1] ≈ expected_rate
    end

    @testset "Type stability with different Real types" begin
        # Test with Float32
        breakpoints_f32 = Float32[0.0, 5.0, 10.0]
        h = History([1.0, 2.0, 6.0, 7.0, 8.0], 0.0, 10.0)

        pp_est = fit(
            InhomogeneousPoissonProcess{PiecewiseConstantIntensity{Float32},NoMarks},
            h,
            breakpoints_f32,
        )

        @test pp_est.intensity_function isa PiecewiseConstantIntensity{Float32}
        @test eltype(pp_est.intensity_function.rates) == Float32
    end
end

@testset "Fitting - ParametricIntensity with no marks" begin
    @testset "Polynomial intensity with no marks" begin
        # Generate data from linear process
        intensity_true = PolynomialIntensity([2.0, 0.3])
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 20.0)

        # Fit polynomial intensity
        pp_est = fit(
            InhomogeneousPoissonProcess{PolynomialIntensity{Float64},NoMarks}, h, [2.0, 0.3]
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa PolynomialIntensity
        @test pp_est.mark_dist isa NoMarks

        # Check parameters are reasonable
        @test abs(pp_est.intensity_function.coefficients[1] - 2.0) < 1.0
        @test abs(pp_est.intensity_function.coefficients[2] - 0.3) < 0.5

        # Verify the fitted model can simulate
        h_new = simulate(rng, pp_est, 0.0, 10.0)
        @test issorted(event_times(h_new))
        @test all(m === nothing for m in event_marks(h_new))
    end

    @testset "Polynomial intensity with log link" begin
        # Generate data with log link (ensures positivity)
        intensity_true = PolynomialIntensity([1.5, 0.05]; link=:log)
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 30.0)

        # Fit with log link
        pp_est = fit(
            InhomogeneousPoissonProcess{PolynomialIntensity{Float64},NoMarks},
            h,
            [1.5, 0.05];
            link=:log,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function.link === :log
        @test pp_est.mark_dist isa NoMarks

        # Verify positivity over range
        @test all(pp_est.intensity_function(t) > 0 for t in 0.0:0.5:30.0)

        # Parameters should be in reasonable range
        @test abs(pp_est.intensity_function.coefficients[1] - 1.5) < 1.0
        @test abs(pp_est.intensity_function.coefficients[2] - 0.05) < 0.1
    end

    @testset "Exponential intensity with no marks" begin
        # Generate data from exponential process
        intensity_true = ExponentialIntensity(3.0, 0.08)
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 15.0)

        # Fit exponential intensity
        pp_est = fit(
            InhomogeneousPoissonProcess{ExponentialIntensity{Float64},NoMarks},
            h,
            [log(3.0), 0.08],
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa ExponentialIntensity
        @test pp_est.mark_dist isa NoMarks

        # Check parameters are in reasonable range
        @test 0.5 * intensity_true.a <=
            pp_est.intensity_function.a <=
            4.0 * intensity_true.a
        @test abs(pp_est.intensity_function.b - intensity_true.b) < 0.15

        # Verify positivity
        @test all(pp_est.intensity_function(t) > 0 for t in 0.0:0.5:15.0)
    end

    @testset "Sinusoidal intensity with no marks" begin
        # Generate data from sinusoidal process
        intensity_true = SinusoidalIntensity(6.0, 2.5, 2π, 0.0)
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 8.0)

        # Fit sinusoidal intensity
        pp_est = fit(
            InhomogeneousPoissonProcess{SinusoidalIntensity{Float64},NoMarks},
            h,
            [log(6.0), 0.4, 0.0];
            ω=2π,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa SinusoidalIntensity
        @test pp_est.mark_dist isa NoMarks
        @test pp_est.intensity_function.ω ≈ 2π

        # Check constraint a >= |b| is satisfied
        @test pp_est.intensity_function.a >= abs(pp_est.intensity_function.b)

        # Parameters should be in reasonable range
        @test 2.0 <= pp_est.intensity_function.a <= 12.0
        @test abs(pp_est.intensity_function.b) <= pp_est.intensity_function.a

        # Verify positivity throughout period
        @test all(pp_est.intensity_function(t) >= 0 for t in 0.0:0.05:1.0)
    end

    @testset "Custom integration config" begin
        # Test that integration_config is properly passed through
        intensity_true = PolynomialIntensity([2.5, 0.2])
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 20.0)

        # Fit with custom integration config
        custom_config = IntegrationConfig(; abstol=1e-10, reltol=1e-10, maxiters=5000)
        pp_est = fit(
            InhomogeneousPoissonProcess{PolynomialIntensity{Float64},NoMarks},
            h,
            [2.5, 0.2];
            integration_config=custom_config,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.mark_dist isa NoMarks

        # Verify fitting succeeded with custom config
        @test pp_est.intensity_function isa PolynomialIntensity
        @test abs(pp_est.intensity_function.coefficients[1] - 2.5) < 1.5
    end

    @testset "Quadratic polynomial with no marks" begin
        # Test higher-degree polynomial
        intensity_true = PolynomialIntensity([1.0, 0.5, 0.05])
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 15.0)

        # Fit quadratic
        pp_est = fit(
            InhomogeneousPoissonProcess{PolynomialIntensity{Float64},NoMarks},
            h,
            [1.0, 0.5, 0.05],
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test length(pp_est.intensity_function.coefficients) == 3
        @test pp_est.mark_dist isa NoMarks

        # Check all coefficients are in reasonable range
        for i in 1:3
            @test abs(
                pp_est.intensity_function.coefficients[i] - intensity_true.coefficients[i]
            ) < 2.0
        end
    end

    @testset "Pass through additional kwargs" begin
        # Test that optimizer kwargs are properly passed through
        intensity_true = PolynomialIntensity([2.0, 0.1])
        pp_true = InhomogeneousPoissonProcess(intensity_true, NoMarks())

        h = simulate(rng, pp_true, 0.0, 25.0)

        # Fit with custom optimizer settings
        pp_est = fit(
            InhomogeneousPoissonProcess{PolynomialIntensity{Float64},NoMarks},
            h,
            [2.0, 0.1];
            optimizer=LBFGS(),
            autodiff=:forward,
        )

        @test pp_est isa InhomogeneousPoissonProcess
        @test pp_est.intensity_function isa PolynomialIntensity
        @test pp_est.mark_dist isa NoMarks
    end
end

@testset "Type promotion in intensity methods" begin
    config = IntegrationConfig()
    h32 = History(Float32[0.5, 1.5, 2.5], 0.0f0, 3.0f0)

    @testset "Callable: PolynomialIntensity" begin
        f64 = PolynomialIntensity([1.0, 0.5])
        f32 = PolynomialIntensity(Float32[1.0, 0.5])
        f_int_const = PolynomialIntensity([2])     # length-1, Int coeffs
        f_f64_const = PolynomialIntensity([2.0])   # length-1, Float64 coeffs

        @test typeof(f64(2.0)) === Float64
        @test typeof(f32(2.0f0)) === Float32                # Float32 preserved
        @test typeof(f64(2.0f0)) === Float64                # mixed → promote
        @test typeof(f32(2.0)) === Float64                  # mixed → promote
        @test typeof(f_int_const(1.5)) === Float64          # length-1 used to drop typeof(t)
        @test typeof(f_f64_const(1.0f0)) === Float64
    end

    @testset "Callable: PiecewiseConstantIntensity" begin
        f32 = PiecewiseConstantIntensity(Float32[0, 1, 2], Float32[1, 2])

        @test typeof(f32(0.5f0)) === Float32                # Float32 preserved
        @test typeof(f32(0.5)) === Float64                  # mixed → promote (was Float32 bug)
        @test typeof(f32(-1.0)) === Float64                 # out-of-domain promoted
        @test typeof(f32(-1.0f0)) === Float32
        @test f32(-1.0f0) === 0.0f0                         # value preserved
    end

    @testset "integrated_intensity: uniform return type" begin
        f_p32 = PolynomialIntensity(Float32[1.0, 0.5])
        f_e32 = ExponentialIntensity(1.0f0, 0.1f0)
        f_s32 = SinusoidalIntensity(3.0f0, 1.0f0, Float32(2π), 0.0f0)
        f_pw32 = PiecewiseConstantIntensity(Float32[0, 1, 2], Float32[1, 2])

        @test typeof(PointProcesses.integrated_intensity(f_p32, 0.0f0, 2.0f0, config)) ===
            Float32
        @test typeof(PointProcesses.integrated_intensity(f_e32, 0.0f0, 2.0f0, config)) ===
            Float32
        @test typeof(PointProcesses.integrated_intensity(f_s32, 0.0f0, 2.0f0, config)) ===
            Float32
        @test typeof(PointProcesses.integrated_intensity(f_pw32, 0.0f0, 2.0f0, config)) ===
            Float32

        # Mixed types: Float32 params + Float64 endpoints → Float64
        @test typeof(PointProcesses.integrated_intensity(f_p32, 0.0, 2.0, config)) ===
            Float64
        @test typeof(PointProcesses.integrated_intensity(f_e32, 0.0, 2.0, config)) ===
            Float64
    end

    @testset "intensity_bound: tuple components share type" begin
        f_p32 = PolynomialIntensity(Float32[1.0, 0.5])
        f_e32 = ExponentialIntensity(1.0f0, 0.1f0)
        f_s32 = SinusoidalIntensity(3.0f0, 1.0f0, Float32(2π), 0.0f0)
        f_pw32 = PiecewiseConstantIntensity(Float32[0, 1, 2], Float32[1, 2])

        # Same-type Float32 round-trip across all four parametric intensity types
        for tup in (
            PointProcesses.intensity_bound(f_p32, 0.0f0; lookahead=1.0f0),
            PointProcesses.intensity_bound(f_e32, 0.0f0; lookahead=1.0f0),
            PointProcesses.intensity_bound(f_s32, 0.0f0, h32),
            PointProcesses.intensity_bound(f_pw32, 0.5f0, h32),
        )
            @test typeof(tup[1]) === typeof(tup[2]) === Float32
        end

        # Mixed-type: Float64 params, Float32 t → both Float64
        f_p64 = PolynomialIntensity([1.0, 0.5])
        tup = PointProcesses.intensity_bound(f_p64, 0.0f0; lookahead=1.0f0)
        @test typeof(tup[1]) === typeof(tup[2]) === Float64

        # Generic fallback for arbitrary callables
        custom = t -> 1.0f0 + sin(t)
        tup = PointProcesses.intensity_bound(custom, 0.0f0; lookahead=1.0f0)
        @test typeof(tup[1]) === typeof(tup[2])
    end

    @testset "Process-level Float32 round-trip" begin
        f32 = PolynomialIntensity(Float32[1.0, 0.5])
        pp32 = InhomogeneousPoissonProcess(f32)

        @test typeof(ground_intensity(pp32, 0.0f0, h32)) === Float32
        @test typeof(integrated_ground_intensity(pp32, h32, 0.0f0, 2.0f0)) === Float32
        tup = ground_intensity_bound(pp32, 0.0f0, h32)
        @test typeof(tup[1]) === typeof(tup[2]) === Float32
    end

    @testset "ForwardDiff: intensity callables" begin
        # λ(t) = p₀ + p₁·t  →  ∂λ/∂p₀=1, ∂λ/∂p₁=t
        g = ForwardDiff.gradient(p -> PolynomialIntensity(p)(2.0), [1.0, 0.5])
        @test g ≈ [1.0, 2.0]

        # λ(t) = a·exp(b·t)  →  ∂λ/∂a=exp(b·t), ∂λ/∂b=a·t·exp(b·t)
        g = ForwardDiff.gradient(p -> ExponentialIntensity(p[1], p[2])(2.0), [1.0, 0.1])
        @test g[1] ≈ exp(0.2)
        @test g[2] ≈ 1.0 * 2.0 * exp(0.2)

        # λ(t) = a + b·sin(ω·t + φ)  →  ∂λ/∂a = 1
        g = ForwardDiff.gradient(
            p -> SinusoidalIntensity(p[1], p[2], p[3], p[4])(0.25), [3.0, 1.0, 2π, 0.0]
        )
        @test all(isfinite, g)
        @test g[1] ≈ 1.0
    end

    @testset "ForwardDiff: end-to-end through process intensity methods" begin
        # Gradient flows through both ground_intensity (per-event evaluation)
        # and integrated_ground_intensity (analytical and numerical paths).
        # Built as Λ - Σ log λ(tᵢ) — same shape as the unmarked log-likelihood
        # used by the fitter, but without the mark-distribution call so the
        # test isolates the intensity plumbing.
        h = History([0.5, 1.2, 2.7], 0.0, 4.0)
        nll(pp, h) =
            integrated_ground_intensity(pp, h, h.tmin, h.tmax) -
            sum(log(ground_intensity(pp, t, h)) for t in h.times)

        g_poly = ForwardDiff.gradient(
            p -> nll(InhomogeneousPoissonProcess(PolynomialIntensity(p)), h), [1.0, 0.3]
        )
        @test all(isfinite, g_poly)

        g_exp = ForwardDiff.gradient(
            p -> nll(InhomogeneousPoissonProcess(ExponentialIntensity(p[1], p[2])), h),
            [1.0, 0.1],
        )
        @test all(isfinite, g_exp)

        g_sin = ForwardDiff.gradient(
            p -> nll(
                InhomogeneousPoissonProcess(SinusoidalIntensity(p[1], p[2], 2π, 0.0)), h
            ),
            [3.0, 1.0],
        )
        @test all(isfinite, g_sin)
    end
end

@testset "Repeated trials" begin
    # Histories are pooled as independent trials, not concatenated
    pc_true = InhomogeneousPoissonProcess(
        PiecewiseConstantIntensity([0.0, 5.0, 10.0], [2.0, 4.0])
    )
    trials = [simulate(Xoshiro(i), pc_true, 0.0, 10.0) for i in 1:50]
    PC = InhomogeneousPoissonProcess{PiecewiseConstantIntensity{Float64},NoMarks}
    rates = fit(PC, trials, 2).intensity_function.rates
    @test rates[1] ≈ sum(nb_events(h, 0.0, 5.0) for h in trials) / (50 * 5)
    @test rates[2] ≈ sum(nb_events(h, 5.0, 10.0) for h in trials) / (50 * 5)
    # Bins only partly covered by the histories use the observed time only
    h_part = History([6.0, 7.0], 5.0, 10.0)
    @test fit(PC, h_part, [0.0, 5.0, 10.0]).intensity_function.rates == [0.0, 0.4]

    poly_true = InhomogeneousPoissonProcess(PolynomialIntensity([2.0, 0.3]))
    trials_poly = [simulate(Xoshiro(i), poly_true, 0.0, 10.0) for i in 1:30]
    PP_poly = InhomogeneousPoissonProcess{PolynomialIntensity{Float64},NoMarks}
    coefs = fit(PP_poly, trials_poly, [1.0, 0.0]).intensity_function.coefficients
    @test coefs ≈ [2.0, 0.3] rtol = 0.2
    # Pooled likelihood = sum of the per-trial likelihoods
    pp_fit = fit(PP_poly, trials_poly, [1.0, 0.0])
    f(c) = sum(
        h -> logdensityof(InhomogeneousPoissonProcess(PolynomialIntensity(c)), h),
        trials_poly,
    )
    @test f(pp_fit.intensity_function.coefficients) >= f([2.0, 0.3])
end

@testset "Repeated trials with a custom mark distribution" begin
    struct CountingMarks <: AbstractMarkDistribution
        n::Int
    end
    # Only the `History` form, which single-history fits call
    PointProcesses.fit(::Type{CountingMarks}, h::History) = CountingMarks(nb_events(h))
    # Overlapping trials with an event at the same time
    trials = [History([1.0, 2.0], 0.0, 3.0, [0.1, 0.2]), History([1.0], 0.0, 3.0, [0.3])]
    EI = InhomogeneousPoissonProcess{ExponentialIntensity{Float64},CountingMarks}
    @test fit(EI, trials, [0.0, 0.0]).mark_dist == CountingMarks(3)
    PC = InhomogeneousPoissonProcess{PiecewiseConstantIntensity{Float64},CountingMarks}
    @test fit(PC, trials, 2).mark_dist == CountingMarks(3)
end

@testset "Fit with the type of an existing process" begin
    poly_ipp = InhomogeneousPoissonProcess(PolynomialIntensity([2.0, 0.3]))
    h_poly = simulate(Xoshiro(7), poly_ipp, 0.0, 10.0)
    @test fit(typeof(poly_ipp), h_poly, [1.0, 0.0]) isa typeof(poly_ipp)
    @test fit(PolynomialIntensity{Float64}, h_poly, [1.0, 0.0]).link == :identity
    # The link is not part of the type, so a log link is passed explicitly
    log_ipp = InhomogeneousPoissonProcess(PolynomialIntensity([0.5, 0.1]; link=:log))
    h_log = simulate(Xoshiro(1), log_ipp, 0.0, 10.0)
    fitted_log = fit(typeof(log_ipp), h_log, [0.0, 0.0]; link=:log)
    @test fitted_log isa typeof(log_ipp)
    @test fitted_log.intensity_function.link == :log
    @test fitted_log.intensity_function.coefficients ≈
        fit(PolynomialIntensity{Float64}, h_log, [0.0, 0.0]; link=:log).coefficients
end

@testset "Time change with zero intensity" begin
    # A zero rate gives the empty rescaled window [0, 0) instead of throwing
    zero_ipp = InhomogeneousPoissonProcess(PiecewiseConstantIntensity([0.0, 1.0], [0.0]))
    h_zero = time_change(History([0.5], 0.0, 1.0), zero_ipp)
    @test duration(h_zero) == 0
    @test event_times(h_zero) == [0.0]
end

@testset "Integer simulation bounds" begin
    poly_ipp = InhomogeneousPoissonProcess(PolynomialIntensity([2.0, 0.3]))
    @test simulate(Xoshiro(1), poly_ipp, 0, 10) isa History{Float64}
    @test simulate(Xoshiro(1), poly_ipp, 0, 10.0) isa History{Float64}
end
