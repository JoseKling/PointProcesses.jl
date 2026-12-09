# Constructor
@test HawkesProcess(1, 1, 2) isa HawkesProcess{Int,NoMarks}
@test HawkesProcess(1, 1, 2.0, Normal()) isa HawkesProcess{Float64,Normal{Float64}}
@test_throws DomainError HawkesProcess(1, 1, 1)
@test_throws DomainError HawkesProcess(-1, 1, 2)

hp = HawkesProcess(1, 1, 2)
h = History(; times=[1.0, 2.0, 4.0], marks=["a", "b", "c"], tmin=0.0, tmax=5.0)
h_big = History(;
    times=BigFloat.([1, 2, 4]), marks=["a", "b", "c"], tmin=BigFloat(0), tmax=BigFloat(5)
)

# Time change
h_transf = time_change(h, hp)
integral =
    (hp.μ * duration(h)) +
    (hp.α / hp.ω) * sum([1 - exp(-hp.ω * (h.tmax - ti)) for ti in h.times])
@test isa(h_transf, typeof(h))
@test h_transf.marks == h.marks
@test h_transf.tmin ≈ 0
@test h_transf.tmax ≈ integral
@test h_transf.times ≈ [1, (2 + (1 - exp(-2)) / 2), 4 + (2 - exp(-2 * 3) - exp(-2 * 2)) / 2]
@test isa(time_change(h_big, hp), typeof(h_big))

# Ground intensity
@test ground_intensity(hp, 1, h) == 1
@test ground_intensity(hp, 2, h) == 1 + hp.α * exp(-hp.ω * 1)

# Integrated ground intensity
@test integrated_ground_intensity(hp, h, h.tmin, h.tmax) ≈ integral
@test integrated_ground_intensity(hp, h, 2, 3) ≈
    hp.μ +
      ((hp.α / hp.ω) * (exp(-hp.ω) - exp(-hp.ω * 2))) +
      ((hp.α / hp.ω) * (1 - exp(-hp.ω)))

# Rand
h_sim = simulate(hp, 0.0, 10.0)
@test issorted(h_sim.times)
@test isa(h_sim, History{Float64,Nothing})
@test isa(simulate(hp, BigFloat(0), BigFloat(10)), History{BigFloat,Nothing})

hp_normal = HawkesProcess(1, 1, 2.0, Normal())
h_sim2 = simulate(hp_normal, 0.0, 10.0)
@test issorted(h_sim2.times)
@test isa(h_sim2, History{Float64,Float64})
@test isa(simulate(hp_normal, BigFloat(0), BigFloat(10)), History{BigFloat,Float64})

# Fit
Random.seed!(123)
params_true = (100.0, 100.0, 200.0)
model = HawkesProcess(params_true...)
h_sim = simulate(model, 0.0, 50.0)
model_est = fit(HawkesProcess{Float64,NoMarks}, h_sim)
params_est = (model_est.μ, model_est.α, model_est.ω)
@test isa(model_est, HawkesProcess)
@test all((params_true .* 0.9) .<= params_est .<= (params_true .* 1.1))
@test isa(fit(HawkesProcess{BigFloat,NoMarks}, h_big), HawkesProcess{BigFloat})
@test isa(
    fit(HawkesProcess{Float64,Normal}, h_sim2), HawkesProcess{Float64,Normal{Float64}}
)

# logdensityof
h_nomarks = History(h.times, h.tmin, h.tmax)
@test logdensityof(hp, h_nomarks) ≈
    sum(log.(hp.μ .+ (hp.α .* [0, exp(-hp.ω), exp(-hp.ω * 2) + exp(-hp.ω * 3)]))) -
      integral

# Type promotion in integrated_ground_intensity (accumulator was Int before)
hp32 = HawkesProcess(0.5f0, 0.1f0, 1.0f0)
h32 = History(Float32[1, 2], 0.0f0, 5.0f0)
@test typeof(integrated_ground_intensity(hp32, h32, 0.0f0, 5.0f0)) === Float32
# Empty history exercises the no-loop path where Int(0) used to leak
h32_empty = History(Float32[], 0.0f0, 5.0f0)
@test typeof(integrated_ground_intensity(hp32, h32_empty, 0.0f0, 5.0f0)) === Float32
# Mixed: Float32 params + Float64 endpoints → Float64
@test typeof(integrated_ground_intensity(hp32, h32, 0.0, 5.0)) === Float64

@testset "Ogata bound" begin
    hp_b = HawkesProcess(1.0, 0.5, 1.0)
    h_b = History([1.0, 2.0], 0.0, 10.0)
    # The bound at an event time counts that event, and holds until the next event
    B, L = ground_intensity_bound(hp_b, 2.0, h_b)
    @test L == Inf
    @test B ≈ 1.0 + 0.5 * (exp(-1.0) + 1.0)
    @test all(ground_intensity(hp_b, t, h_b) <= B for t in 2.0:0.01:10.0)
    # Ogata simulation matches the exact expected count of a Hawkes process started
    # empty at 0: E[N(0, T)] = μT/(1-ψ) - μψ/(ω(1-ψ)²) (1 - exp(-ω(1-ψ)T))
    counts = [nb_events(simulate_ogata(Xoshiro(i), hp_b, 0.0, 50.0)) for i in 1:2000]
    @test mean(counts) ≈ 100 - 2 * (1 - exp(-25)) atol = 2
    # Hawkes components of an independent multivariate process now have a bound
    imp_b = IndependentMultivariateProcess([hp_b, hp_b])
    h_b2 = History([[1.0], [2.0]], 0.0, 10.0)
    @test ground_intensity_bound(imp_b, 2.0, h_b2, 1) ==
        ground_intensity_bound(hp_b, 2.0, History([1.0], 0.0, 10.0))
end

@testset "No excitation (α = 0)" begin
    # A single event gives α = ω = 0, which must behave as a Poisson process, not NaN
    h_one = History([3.0], 0.0, 10.0)
    hp_one = fit(HawkesProcess{Float64,NoMarks}, h_one)
    @test hp_one.α == 0
    @test logdensityof(hp_one, h_one) ≈ log(0.1) - 1
    @test integrated_ground_intensity(hp_one, h_one, 0.0, 10.0) ≈ 1
    @test time_change(h_one, hp_one).times ≈ [0.3]
    @test nb_events(simulate(Xoshiro(1), HawkesProcess(1.0, 0.0, 0.0), 0.0, 10.0)) > 0
    # An empty history gives μ = 0 as well
    h_none = History(Float64[], 0.0, 10.0)
    @test logdensityof(fit(HawkesProcess{Float64,NoMarks}, h_none), h_none) == 0
end

@testset "Bare type fit and bounds" begin
    h_bare = simulate(Xoshiro(4), HawkesProcess(1.0, 0.5, 1.0), 0.0, 100.0)
    @test fit(HawkesProcess, h_bare) isa HawkesProcess{Float64,NoMarks}
    @test_throws ArgumentError fit(HawkesProcess, History([1.0], 0.0, 2.0, [0.5]))
    @test simulate(Xoshiro(1), HawkesProcess(1.0, 0.5, 1.0), 0, 10) isa History{Float64}
    @test_throws DomainError simulate(HawkesProcess(1.0, 0.5, 1.0), 10.0, 5.0)
end

@testset "Time change with μ = 0" begin
    # A process fitted to an empty history has μ = 0, so the rescaled window is [0, 0)
    h_none = History(Float64[], 0.0, 10.0)
    @test duration(time_change(h_none, HawkesProcess(0.0, 0.0, 0.0))) == 0
    # e.g. one empty dimension of a multivariate history
    h_2d = History([[0.1, 0.4, 0.7, 1.5, 2.2], Float64[]], 0.0, 3.0)
    imp_2d = fit([HawkesProcess, HawkesProcess], h_2d)
    @test nb_events(time_change(h_2d, imp_2d)) == 5
    @test 0 <= statistic(KSDistance{Uniform}, imp_2d, h_2d) <= 1
end
