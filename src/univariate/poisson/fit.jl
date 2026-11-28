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

# Bare type: floating-point rate and no marks (marked histories must give the mark type).
function StatsAPI.fit(
    ::Type{PoissonProcess}, h::Union{History,AbstractVector{<:History}}; kwargs...
)
    pptype = PoissonProcess{default_param_type(h),default_mark_type(h)}
    return fit(pptype, h; kwargs...)
end

## Bayesian fit (only for MultivariatePoissonProcess)

function fit_map(
    ::Type{<:MultivariatePoissonProcess},
    prior::MultivariatePoissonProcessPrior,
    ss::PoissonProcessStats;
    kwargs...,
)
    (; α, β) = prior
    posterior_nb_events = [sum(==(d), ss.dims) for d in 1:length(α)] .+ α
    posterior_duration = ss.duration + β
    λ = convert(Vector{Float64}, posterior_nb_events ./ posterior_duration)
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
