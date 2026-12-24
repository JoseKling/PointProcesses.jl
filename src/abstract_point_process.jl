"""
    AbstractPointProcess

Abstract type for temporal point processes.

To implement a point process, one must subtype `AbstractPointProcess` and provide
implementations for the methods below.
- `mark_distribution(pp, t, h, d)`
- `ground_intensity(pp, t, h, d)`
- `integrated_ground_intensity(pp, h, a, b, d)`
- `ground_intensity_bound(pp, t, h, d)`
In all the cases, `pp` is the point process being implemented, `t` is the instant in
which the function will be evaluated, `h` is the history up to `t`, `[a, b)` is the interval
over which the intensity is integrated and `d` is the dimension.
Given those, this file provides the vector-valued versions of the methods above, plus
`intensity`, `log_intensity`, `sample_mark` and `time_change`.
There are no generic fallbacks for `fit(Type{pp}, h)`, `simulate(rng, pp, tmin, tmax)` and
`logdensityof(pp, h)`, so those must be implemented for each process.
Other methods should be implemented if performance is an issue.
The process is expected to have a field `mark_dist::Vector{<:AbstractMarkDistribution}`. If this
field is not present, `Base.ndims(pp)` must also be implemented.
"""
abstract type AbstractPointProcess end

@inline DensityInterface.DensityKind(::AbstractPointProcess) = HasDensity()

"""
    Base.ndims(pp)

Return the number of dimensions for a temporal point process `pp`.
"""
Base.ndims(pp::AbstractPointProcess) = length(pp.mark_dists)

"""
    mark_distribution(pp, t, h)
    mark_distribution(pp, t, d, h)
    mark_distribution(md, t, d, h)

Compute the distribution of marks for a temporal point process `pp` knowing that an event takes place at time `t` after history `h`.
For multivariate processes, it returns a vector of mark distributions for each dimension.

`mark_distribution(pp, t, h, d)` computes the mark distribution for a multivariate process `pp` at dimension `d`.

Given a mark distribution `md` instead of a process, `mark_distribution(md, t, h)` returns the
distribution of marks at time `t` after history `h`. This is the method that a custom
`AbstractMarkDistribution` must implement, and it must work for empty histories.
"""
function mark_distribution(pp::AbstractPointProcess, t, h::History)
    return [mark_distribution(pp, t, d, h) for d in 1:ndims(pp)]
end

function mark_distribution(pp::AbstractPointProcess, t, d::Int, h::History)
    return mark_distribution(pp.mark_dists[d], t, d, h)
end

function sample_mark(rng::AbstractRNG, pp::AbstractPointProcess, t, d::Int, h::History)
    return sample_mark(rng, pp.mark_dists[d], t, d, h)
end

function sample_mark(pp::AbstractPointProcess, t, h::History, d::Int)
    return sample_mark(default_rng(), pp, t, h, d)
end

"""
    ground_intensity(pp, t, h)
    ground_intensity(pp, t, d, h)

Compute the ground intensity for a temporal point process `pp` applied to history `h` at time `t`.
For multivariate processes, it returns a vector of ground intensities for each dimension.

`ground_intensity(pp, t, d, h)` computes the ground intensity for a process `pp` at time `t` and dimension `d`.

The ground intensity quantifies the instantaneous risk of an event with any mark occurring at time `t` after history `h`:
```
λg(t|h) = Σₘ λ(t,m|h)
```
"""
function ground_intensity(pp::AbstractPointProcess, t, h::History)
    return [ground_intensity(pp, t, d, h) for d in 1:ndims(pp)]
end

"""
    integrated_ground_intensity(pp, h, a, b)

Compute the integrated ground intensity (or compensator) `Λ(t|h)` for a temporal point process `pp` applied to history `h` on interval `[a, b)` on all dimensions:
```
Λ(h) = ∫ λg(t|h) dt
```

`integrated_ground_intensity(pp, a, b, d, h)` computes the integrated ground intensity for a process `pp` at dimension `d`.
"""
function integrated_ground_intensity(pp::AbstractPointProcess, a, b, h::History)
    return [integrated_ground_intensity(pp, a, b, d, h) for d in 1:ndims(pp)]
end

"""
    ground_intensity_bound(pp, t, h)
    ground_intensity_bound(pp, t, d, h)

Compute a local upper bound on the ground intensity for a temporal point process `pp` applied to history `h` at time `t`.

Return a tuple of the form `(B, L)` satisfying `λg(t|h) ≤ B` for all `u ∈ [t, t+L)`.

`ground_intensity_bound(pp, t, d, h)` computes a local upper bound for a multivariate process `pp` at at time `t` and dimension `d`.
"""
function ground_intensity_bound(pp::AbstractPointProcess, t, h::History)
    return [ground_intensity_bound(pp, t, d, h) for d in 1:ndims(pp)]
end

"""
    intensity(pp, m, t, h)
    intensity(pp, m, t, d, h)

Compute the conditional intensity for a temporal point process `pp` applied to history `h` and event `(t, m)`.
For multivariate processes, it returns a vector of intensities for each dimension.

`intensity(pp, m, t, h, d)` computes the intensity for a multivariate process `pp` at dimension `d`.

The conditional intensity function `λ(t,m|h)` quantifies the instantaneous risk of an event with mark `m` occurring at time `t` after history `h`.
"""
function intensity(pp::AbstractPointProcess, m, t, d::Int, h::History)
    return ground_intensity(pp, t, d, h) * densityof(pp.mark_dists[d], t, d, h, m)
end

function intensity(pp::AbstractPointProcess, m, t, h::History)
    return [intensity(pp, m, t, d, h) for d in 1:ndims(pp)]
end

"""
    log_intensity(pp, m, t, h)
    log_intensity(pp, m, t, d, h)

Compute the logarithm of the conditional intensity for a temporal point process `pp` applied to history `h` and event `(t, m)`.
For multivariate processes, it returns a vector of log intensities for each dimension.

`log_intensity(pp, m, t, d, h)` computes the log intensity for a multivariate process `pp` at dimension `d`.
"""
function log_intensity(pp::AbstractPointProcess, m, t, d::Int, h::History)
    return log(intensity(pp, m, t, d, h))
end

function log_intensity(pp::AbstractPointProcess, m, t, h::History)
    return [log_intensity(pp, m, t, d, h) for d in 1:ndims(pp)]
end

"""
    simulate([rng,] pp, tmin, tmax)

Generate an event record from the point process `pp` on the interval [tmin, tmax).

# Technical Remark
Simulating events using types other than `Float64` may cause underflow issues, causing an error to be raised because of repeated event times. This is because the `rand` method from `Distributions.jl` always returns `Float64` values.
"""
function simulate(rng::AbstractRNG, pp::AbstractPointProcess, tmin, tmax)
    return simulate_ogata(rng, pp, tmin, tmax)
end

function time_change(h::History{T}, pp::AbstractPointProcess) where {T}
    check_ndims(h, pp)
    tmin = typemax(T)
    tmax = typemin(T)
    transformed_times = [zeros(T, nb_events(h, d)) for d in 1:ndims(pp)]
    for d in 1:ndims(pp)
        Λ(t) = integrated_ground_intensity(pp, min_time(h), t, d, h)
        transformed_times[d] .= Λ.(event_times(h, d))
        new_tmin = Λ(min_time(h))
        tmin = new_tmin < tmin ? new_tmin : tmin
        new_tmax = Λ(max_time(h))
        tmax = new_tmax > tmax ? new_tmax : tmax
    end
    transformed_marks = [collect(event_marks(h, d)) for d in 1:ndims(pp)]
    return History(transformed_times, tmin, tmax, transformed_marks)
end

"""
    fit(::Type{PP}, h)
    fit(::Type{PP}, histories)

Fit a point process of type `PP` to one or several histories.

Not implemented by default.
"""
StatsAPI.fit
#=
Throw a `DimensionMismatch` unless history `h` and process `pp` have the same number of
dimensions.
=#
function check_ndims(h::History, pp::AbstractPointProcess)
    if ndims(h) != ndims(pp)
        throw(
            DimensionMismatch(
                "The history has $(ndims(h)) dimensions but the process has $(ndims(pp))."
            ),
        )
    end
    return nothing
end
