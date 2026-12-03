"""
    MonteCarloTest <: PointProcessTest

An object containing the results of a non-bootstrap based goodness-of-fit test.
The p-value of the test is calculated as
    p = (count(sim_stats ≥ stat) + 1) / (n_sims + 1).

# Fields
- `n_sims::Int`: number of simulations performed
- `stat::Float64`: observed test statistic value
- `sim_stats::Vector{Float64}`: test statistics from simulated data
"""
struct MonteCarloTest <: PointProcessTest
    n_sims::Int
    stat::Float64
    sim_stats::Vector{Float64}
end

function StatsAPI.pvalue(nbt::MonteCarloTest)
    return (count(>=(nbt.stat), nbt.sim_stats) + 1) / (nbt.n_sims + 1)
end

"""
    MonteCarloTest(S::Type{<:Statistic}, pp::AbstractPointProcess, h::History; n_sims::Int=1000, rng::AbstractRNG=default_rng())

Perform a goodness-of-fit test using simulation without bootstrap resampling, comparing
the test statistic computed on the observed data against the distribution of the same
statistic computed on data simulated from the fitted model.

If λ₀(t) is the true intensity function of the process that generated the observed
history, and λ(t; θ) is a a parametrization of the intensity, then there are two forms
for the null hypothesis:

    1. H₀: λ₀(t) = λ(t; θ₀)
    2. H₀: There exists parameters θₒ such that λ₀(t) = λ(t; θ₀)

If `pp` is an instance of an `AbstractPointProcess`, the null hypothesis 1 is considered, if
a `pp` is a `Type{<:AbstractPointProcess}`, the method uses null hypothesis 2.

Notice that this test is better suited when the parameter θ₀ is known (form 1), since this
procedure does not account for parameter estimation error. For more details on this, see
[BabuRao2004](@cite),
[ReynaudBouret2014](@cite), 
[Kling2025](@cite).

# Arguments
- `S::Type{<:Statistic}`: the type of test statistic to use
- `pp::Union{AbstractPointProcess, Type{<:AbstractPointProcess}}`: the null hypothesis model family
- `h::History`: the observed event history
- `n_sims::Int=1000`: number of simulations to perform for the test
- `rng::AbstractRNG=default_rng()`: Random number generator. If `pp` is a type, it is also
  passed to `fit(pp, h; rng)`, so custom `fit` methods must accept an `rng` keyword.

# Returns
- `MonteCarloTest`: test result object containing the observed statistic, simulated statistics, and test metadata

# Example
```julia
# Test null hypothesis of form 1. Known θ₀
test = MonteCarloTest(KSDistance(Exponential), HawkesProcess(1, 1, 2), history; n_sims=1000)
p = pvalue(test)
# Test null hypothesis of form 2. Unknown θ₀
test = MonteCarloTest(KSDistance(Exponential), HawkesProcess, history; n_sims=1000)
p = pvalue(test)
```
"""
function MonteCarloTest(
    S::Type{<:Statistic},
    pp::AbstractPointProcess,
    h::History;
    n_sims::Int=1000,
    rng::AbstractRNG=default_rng(),
)
    isempty(h.times) && @warn "Event history is empty."

    # Calculate statistic from data
    stat = statistic(S, pp, h)

    # Initialize vector with test statistics from simulations
    sim_stats = Vector{typeof(stat)}(undef, n_sims)

    # One seed per simulation, drawn before spawning tasks, so that the results depend
    # only on `rng` and not on the number of threads or on task scheduling.
    seeds = rand(rng, UInt, n_sims)

    # Split the simulations in one chunk per thread
    chunk_size = max(1, cld(n_sims, Threads.nthreads()))

    tasks = map(Iterators.partition(1:n_sims, chunk_size)) do idxs
        Threads.@spawn for i in idxs
            local_rng = Xoshiro(seeds[i])
            # Simulates a process and uses the initial process
            # to calculate the test statistic
            sim = simulate(local_rng, pp, h.tmin, h.tmax)
            sim_stats[i] = statistic(S, pp, sim)
        end
    end
    fetch.(tasks)
    return MonteCarloTest(n_sims, stat, sim_stats)
end

function MonteCarloTest(
    S::Type{<:Statistic},
    PP::Type{<:AbstractPointProcess},
    h::History;
    rng::AbstractRNG=default_rng(),
    kwargs...,
)
    if isempty(h.times)
        throw(ArgumentError("Test is not valid for empty event history."))
    end

    # `rng` also drives the fit (e.g. the random initialization of the Hawkes EM), so that
    # a seeded test is reproducible. As in `BootstrapTest`, `fit(PP, h)` must accept it.
    pp_est = fit(PP, h; rng=rng)
    return MonteCarloTest(S, pp_est, h; rng=rng, kwargs...)
end
