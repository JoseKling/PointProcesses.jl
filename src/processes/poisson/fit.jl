## Fit MLE
function StatsAPI.fit(
    ::Type{<:PoissonProcess}, MDs::Vector, h::History{T}; kwargs...
) where {T<:Real}
    if length(MDs) != ndims(h)
        throw(
            DimensionMismatch(
                "Number of mark distribution types must match number of dimensions in history. History has $(ndims(h)) dimensions, got $(length(MDs))",
            ),
        )
    end
    mark_dists = [fit(MDs[d], d, h) for d in eachindex(MDs)]
    λ = [nb_events(h, d) / duration(h) for d in eachindex(MDs)]
    return PoissonProcess(T.(λ), mark_dists)
end

function StatsAPI.fit(
    PP::Type{<:PoissonProcess},
    MD::Type{<:PointProcessMarkDistribution},
    h::History;
    kwargs...,
)
    return fit(PP, [MD for _ in 1:ndims(h)], h; kwargs...)
end

# function StatsAPI.fit(
#     ::Type{PoissonProcess{R,D}}, ss::PoissonProcessStats{R1,R2}; kwargs...
# ) where {R<:Real,D,R1<:Real,R2<:Real}
#     λ = convert(R, ss.nb_events / ss.duration)
#     mark_dist = fit(D, ss.marks, ss.weights)
#     return PoissonProcess(λ, mark_dist)
# end

# function StatsAPI.fit(
#     pptype::Type{PoissonProcess{R,D}}, hs::AbstractVector{<:History}; kwargs...
# ) where {R,D}
#     ss = suffstats(pptype, hs)
#     return fit(pptype, ss)
# end

# ## Bayesian fit (only for MultivariatePoissonProcess)

# function fit_map(
#     ::Type{<:MultivariatePoissonProcess},
#     prior::MultivariatePoissonProcessPrior,
#     ss::PoissonProcessStats;
#     kwargs...,
# )
#     (; α, β) = prior
#     if any(dim -> !(1 <= something(dim, 1) <= length(α)), ss.dims)
#         throw(
#             DimensionMismatch(
#                 "The events have dimensions outside 1:$(length(α)), the dimensions of the prior.",
#             ),
#         )
#     end
#     # Weighted event count per dimension, consistent with the weighted `ss.duration`.
#     # Events of a univariate history have `dims == nothing` and belong to dimension 1.
#     nb_events_per_dim = [
#         sum(
#             w for (dim, w) in zip(ss.dims, ss.weights) if something(dim, 1) == d;
#             init=zero(eltype(ss.weights)),
#         ) for d in eachindex(α)
#     ]
#     # The posterior of each rate is Gamma(nb_events + α, rate = duration + β), whose mode
#     # is (nb_events + α - 1) / (duration + β) when nb_events + α >= 1, and 0 otherwise.
#     posterior_shape = nb_events_per_dim .+ α
#     posterior_rate = ss.duration + β
#     λ = convert(Vector{Float64}, max.(posterior_shape .- 1, 0) ./ posterior_rate)
#     return PoissonProcess(λ; check_args=false)
# end

# """
#     fit_map(::Type{<:MultivariatePoissonProcess}, prior::MultivariatePoissonProcessPrior, h)
#     fit_map(::Type{<:MultivariatePoissonProcess}, prior::MultivariatePoissonProcessPrior, histories[, weights])

# Maximum a posteriori estimate of a multivariate Poisson process under a Gamma `prior`.

# The rate of dimension `d` is the mode of its Gamma posterior, `(n_d + α[d] - 1) / (T + β)`,
# where `n_d` is the number of events in dimension `d` and `T` is the total duration (both
# weighted by `weights`). The histories must have `length(prior.α)` dimensions.

# A dimension without events gets a positive rate only if `α[d] > 1`. With `α[d] <= 1`, the
# posterior mode, and therefore the estimated rate, is 0.
# """
# function fit_map(
#     pptype::Type{<:MultivariatePoissonProcess},
#     prior::MultivariatePoissonProcessPrior,
#     args...;
#     kwargs...,
# )
#     check_prior_ndims(prior, first(args))
#     ss = suffstats(pptype, args...)
#     return fit_map(pptype, prior, ss; kwargs...)
# end

# function check_prior_ndims(prior::MultivariatePoissonProcessPrior, h::History)
#     if ndims(h) != length(prior.α)
#         throw(
#             DimensionMismatch(
#                 "The history has $(ndims(h)) dimensions but the prior has $(length(prior.α)).",
#             ),
#         )
#     end
#     return nothing
# end

# function check_prior_ndims(
#     prior::MultivariatePoissonProcessPrior, hs::AbstractVector{<:History}
# )
#     foreach(h -> check_prior_ndims(prior, h), hs)
#     return nothing
# end
