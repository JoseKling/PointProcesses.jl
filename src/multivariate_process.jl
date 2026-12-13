"""
    AbstractMultivariateProcess

Abstract type for multivariate temporal point processes.

To implement a multivariate process, one must subtype `AbstractMultivariateProcess` and provide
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
abstract type AbstractMultivariateProcess <: AbstractPointProcess end

Base.ndims(pp::AbstractMultivariateProcess) = length(pp.mark_dist)

function mark_distribution(pp::AbstractMultivariateProcess, t, h::MultivariateHistory)
    return [mark_distribution(pp, t, h, d) for d in 1:ndims(pp)]
end

function sample_mark(
    rng::AbstractRNG, pp::AbstractMultivariateProcess, t, h::MultivariateHistory, d::Int
)
    return sample_mark(rng, pp.mark_dist[d], t, h)
end

function sample_mark(pp::AbstractMultivariateProcess, t, h::MultivariateHistory, d::Int)
    return sample_mark(default_rng(), pp, t, h, d)
end

function ground_intensity(pp::AbstractMultivariateProcess, t, h::MultivariateHistory)
    return [ground_intensity(pp, t, h, d) for d in 1:ndims(pp)]
end

function integrated_ground_intensity(
    pp::AbstractMultivariateProcess, h::MultivariateHistory, a, b
)
    return [integrated_ground_intensity(pp, h, a, b, d) for d in 1:ndims(pp)]
end

function ground_intensity_bound(pp::AbstractMultivariateProcess, t, h::MultivariateHistory)
    return [ground_intensity_bound(pp, t, h, d) for d in 1:ndims(pp)]
end

function intensity(pp::AbstractMultivariateProcess, m, t, h::MultivariateHistory, d::Int)
    return ground_intensity(pp, t, h, d) * densityof(pp.mark_dist[d], t, h, m)
end

function intensity(pp::AbstractMultivariateProcess, m, t, h::MultivariateHistory)
    return [intensity(pp, m, t, h, d) for d in 1:ndims(pp)]
end

function log_intensity(
    pp::AbstractMultivariateProcess, m, t, h::MultivariateHistory, d::Int
)
    return log(intensity(pp, m, t, h, d))
end

function log_intensity(pp::AbstractMultivariateProcess, m, t, h::MultivariateHistory)
    return [log_intensity(pp, m, t, h, d) for d in 1:ndims(pp)]
end

"""
    check_ndims(h, pp)

Throw a `DimensionMismatch` unless the history `h` and the multivariate process `pp` have
the same number of dimensions.
"""
function check_ndims(h::AbstractHistory, pp::AbstractMultivariateProcess)
    if ndims(h) != ndims(pp)
        throw(
            DimensionMismatch(
                "The history has $(ndims(h)) dimensions but the process has $(ndims(pp))."
            ),
        )
    end
    return nothing
end

function time_change(h::AbstractHistory{T,M}, pp::AbstractMultivariateProcess) where {T,M}
    check_ndims(h, pp)
    tmin = typemax(T)
    tmax = typemin(T)
    transformed_times = [zeros(T, nb_events(h, d)) for d in 1:ndims(pp)]
    for d in 1:ndims(pp)
        Λ(t) = integrated_ground_intensity(pp, h, min_time(h), t, d)
        transformed_times[d] .= Λ.(event_times(h, d))
        new_tmin = Λ(min_time(h))
        tmin = new_tmin < tmin ? new_tmin : tmin
        new_tmax = Λ(max_time(h))
        tmax = new_tmax > tmax ? new_tmax : tmax
    end
    transformed_marks = [collect(event_marks(h, d)) for d in 1:ndims(pp)]
    return History(transformed_times, tmin, tmax, transformed_marks)
end

# `time_change(::UnivariateHistory, ::AbstractUnivariateProcess)` and the method above are
# ambiguous for a univariate history and a multivariate process; resolve towards the
# dimension-checked implementation above.
function time_change(h::UnivariateHistory, pp::AbstractMultivariateProcess)
    return invoke(time_change, Tuple{AbstractHistory,AbstractMultivariateProcess}, h, pp)
end
