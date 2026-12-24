"""
    IndependentProcesses{P}

Bundles multiple independent processes as a single process.

# Fields
- `processes::Vector{P}`: vector of point processes
- `processes_dims::Vector{Int}`: vector mapping processes to the dimension they start (a process may bu multivariate)
"""
struct IndependentProcesses{P<:AbstractPointProcess} <: AbstractPointProcess
    processes::Vector{P}
    processes_dims::Vector{Int}

    function IndependentProcesses(processes::AbstractVector{<:AbstractPointProcess})
        processes_dims = cumsum([ndims(process) for process in processes])
        P = promote_type([typeof(process) for process in processes]...)
        return new{P}(processes, processes_dims)
    end
end

function Base.show(io::IO, pp::IndependentProcesses)
    return print(io, "IndependentProcesses($(pp.processes))")
end

Base.ndims(pp::IndependentProcesses) = sum(process -> ndims(process), pp.processes)

## AbstractPointProcess interface
function ground_intensity(pp::IndependentProcesses, t, d::Int, h::History)
    check_ndims(h, pp)
    (process_idx, process_dim) = dimension_to_process(pp, d)
    d1 = pp.processes_dims[process_idx]
    d2 = pp.processes_dims[process_idx + 1] - 1
    return ground_intensity(pp.processes[process_idx], t, process_dim, History(h, d1:d2))
end

function intensity(pp::IndependentProcesses, m, t, d::Int, h::History)
    check_ndims(h, pp)
    (process_idx, process_dim) = dimension_to_process(pp, d)
    d1 = pp.processes_dims[process_idx]
    d2 = pp.processes_dims[process_idx + 1] - 1
    return intensity(pp.processes[process_idx], m, t, process_dim, History(h, d1:d2))
end

function mark_distribution(pp::IndependentProcesses, t, d::Int, h::History)
    check_ndims(h, pp)
    (process_idx, process_dim) = dimension_to_process(pp, d)
    d1 = pp.processes_dims[process_idx]
    d2 = pp.processes_dims[process_idx + 1] - 1
    return mark_distribution(pp.processes[process_idx], t, process_dim, History(h, d1:d2))
end

function ground_intensity_bound(pp::IndependentProcesses, t, d::Int, h::History)
    check_ndims(h, pp)
    (process_idx, process_dim) = dimension_to_process(pp, d)
    d1 = pp.processes_dims[process_idx]
    d2 = pp.processes_dims[process_idx + 1] - 1
    return ground_intensity_bound(
        pp.processes[process_idx], t, process_dim, History(h, d1:d2)
    )
end

function integrated_ground_intensity(pp::IndependentProcesses, a, b, d::Int, h::History)
    check_ndims(h, pp)
    (process_idx, process_dim) = dimension_to_process(pp, d)
    d1 = pp.processes_dims[process_idx]
    d2 = pp.processes_dims[process_idx + 1] - 1
    return integrated_ground_intensity(
        pp.processes[process_idx], a, b, process_dim, History(h, d1:d2)
    )
end

function DensityInterface.logdensityof(pp::IndependentProcesses, h::History)
    check_ndims(h, pp)
    total = 0.0
    for n in eachindex(pp.processes)
        d1 = pp.processes_dims[n]
        d2 = pp.processes_dims[n + 1] - 1
        total += logdensityof(pp.processes[n], History(h, d1:d2))
    end
    return total
end

function time_change(h::History{R,M}, pp::IndependentProcesses) where {R<:Real,M}
    check_ndims(h, pp)
    histories = [
        time_change(
            History(h, pp.processes_dims[n]:(pp.processes_dims[n + 1] - 1)), pp.processes[n]
        ) for n in eachindex(pp.processes)
    ]
    return accumulate((h1, h2) -> stack(h1, h2), histories)
end

function simulate(rng::AbstractRNG, pp::IndependentProcesses, tmin, tmax)
    histories = [
        simulate(rng, pp.processes[n], tmin, tmax) for n in eachindex(pp.processes)
    ]
    return accumulate((h1, h2) -> stack(h1, h2), histories)
end

function StatsAPI.fit(
    proc_types::AbstractVector{<:AbstractPointProcess},
    proc_dims::AbstractVector{Int},
    h::History{R,M};
    kwargs...,
) where {R<:Real,M}
    if length(proc_types) != length(proc_dims)
        throw(
            ArgumentError(
                "The number of processes must match the nuber of dimensions given."
            ),
        )
    end
    if sum(proc_dims) != ndims(h)
        throw(
            DimensionMismatch(
                "The total number of dimensions must match the number of dimensions in the history",
            ),
        )
    end
    processes = AbstractPointProcess[]
    cumsum_dims = cumsum(proc_dims)
    d1 = 1
    for n in eachindex(proc_types)
        d2 = cumsum_dims[n]
        push!(processes, fit(proc_types[n], History(h, d1:d2); kwargs...))
        d1 = d2 + 1
    end
    return IndependentProcesses(processes)
end

function StatsAPI.fit(
    proc_types::AbstractVector{<:AbstractPointProcess}, h::History{R,M}; kwargs...
) where {R<:Real,M}
    return fit(proc_types, ones(length(proc_types)), h)
end

function dimension_to_process(imp::IndependentProcesses, d::Int)
    process_idx = findlast(d .>= imp.processes_dims)
    process_dim = d - imp.processes_dims[process_idx] + 1
    return (process_idx, process_dim)
end
