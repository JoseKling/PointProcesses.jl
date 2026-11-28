## Fit MLE
function StatsAPI.fit(::Type{PoissonProcess{R,D}}, h::History; kwargs...) where {R,D}
    mark_dist = fit(D, h.marks)
    λ = nb_events(h) / duration(h)
    return PoissonProcess(R(λ), mark_dist)
end

function StatsAPI.fit(
    ::Type{PoissonProcess{R,D}}, ss::PoissonProcessStats{R1,R2}; kwargs...
) where {R<:Real,D,R1<:Real,R2<:Real}
    λ = convert(R, ss.nb_events / ss.duration)
    mark_dist = fit(D, ss.marks, ss.weights)
    return PoissonProcess(λ, mark_dist)
end

function StatsAPI.fit(
    pptype::Type{PoissonProcess{R,D}}, hs::AbstractVector{<:History}; kwargs...
) where {R,D}
    ss = suffstats(pptype, hs)
    return fit(pptype, ss)
end

## Bayesian fit (only for MultivariatePoissonProcess)

function fit_map(
    ::Type{<:MultivariatePoissonProcess},
    prior::MultivariatePoissonProcessPrior,
    ss::PoissonProcessStats;
    kwargs...,
)
    (; α, β) = prior
    # Weighted event count per dimension, consistent with the weighted `ss.duration`.
    # Events of a univariate history have `dims == nothing` and belong to dimension 1.
    nb_events_per_dim = [
        sum(
            w for (dim, w) in zip(ss.dims, ss.weights) if something(dim, 1) == d;
            init=zero(eltype(ss.weights)),
        ) for d in eachindex(α)
    ]
    # The posterior of each rate is Gamma(nb_events + α, rate = duration + β), whose mode
    # is (nb_events + α - 1) / (duration + β) when nb_events + α >= 1, and 0 otherwise.
    posterior_shape = nb_events_per_dim .+ α
    posterior_rate = ss.duration + β
    λ = convert(Vector{Float64}, max.(posterior_shape .- 1, 0) ./ posterior_rate)
    return PoissonProcess(λ; check_args=false)
end

function fit_map(
    pptype::Type{<:MultivariatePoissonProcess},
    prior::MultivariatePoissonProcessPrior,
    args...;
    kwargs...,
)
    ss = suffstats(pptype, args..., kwargs...)
    return fit_map(pptype, prior, ss)
end
