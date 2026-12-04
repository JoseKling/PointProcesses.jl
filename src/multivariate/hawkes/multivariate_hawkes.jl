"""
    MultivariateHawkesProcess{T<:Real,D<:PointProcessMarkDistribution} <: AbstractMultivariateProcess

Multivariate marked temporal Hawkes process with exponential decay kernels.

For a process with M marginal dimensions (d = 1, 2, ..., M), the ground intensity
function of the d-th dimension is given by:

    λ_d^g(t) = μ_d + ∑_{l=1..M} ∑_{tᵢˡ < t} α_{d,l} exp(-ω_d(t - tᵢˡ))

where `tᵢˡ` is the i-th event time in the l-th dimension, `μ_d` is the baseline
intensity for dimension `d`, `α_{d,l}` is the excitation weight from dimension `l` to 
dimension `d`, and `ω_d` is the decay rate for dimension `d`.

μ and ω are vectors of length M with elements μ_d, ω_d, and α is an M×M
matrix with elements α_{d,l} representing the excitation from dimension l to dimension d.

Each dimension has its own mark distribution, all sharing the same type `D`. For a
process without additional marks (standard multivariate Hawkes), `D = NoMarks`. To
mix different mark distribution types across dimensions, convert the vector
explicitly, e.g. `mark_dist = Vector{PointProcessMarkDistribution}(mark_dist)`.

This is the 'Linear Multidimensional EHP' in Section 2 of
[Bonnet, Dion-Blanc and Perrin (2024)](https://arxiv.org/pdf/2410.05008v1).

# Fields
- `μ::Vector{<:Real}`: Baseline intensity (immigration rate) for each dimension.
- `α::Matrix{<:Real}`: Excitation matrix where `α[d, l]` is the excitation from dimension `l` to dimension `d`.
- `ω::Vector{<:Real}`: Decay rate for each dimension.
- `mark_dist::Vector{PointProcessMarkDistribution}`: Mark distribution for each dimension.

# Examples
```julia
# 2-dimensional Hawkes process with mutual excitations
μ = [0.1, 0.2]
α = [0.1 0.05; 0.02 0.15]  # α[d,l] = excitation from dim l to dim d
ω = [0.5, 0.6]
hp = HawkesProcess(μ, α, ω)

# 2-dimensional Hawkes process with independent components
μ = [0.1, 0.2]
α = [0.1, 0.2]  # Self-excitation only
ω = [0.5, 0.6]
hp = HawkesProcess(μ, α, ω)

# With custom mark distributions
using Distributions
mark_dist = [Categorical([0.5, 0.5]), Categorical([0.3, 0.7])]
hp = HawkesProcess(μ, α, ω, mark_dist)
```
"""
struct MultivariateHawkesProcess{T<:Real} <: AbstractMultivariateProcess
    μ::Vector{T}
    α::Matrix{T}
    ω::Vector{T}
    mark_dist::Vector{PointProcessMarkDistribution}

    function MultivariateHawkesProcess(
        μ::Vector{<:Real},
        α::Matrix{<:Real},
        ω::Vector{<:Real},
        mark_dist::Vector{<:PointProcessMarkDistribution};
        check_args::Bool=true,
    )
        check_args && check_args_Hawkes(μ, α, ω, mark_dist)
        R = promote_type(eltype(μ), eltype(α), eltype(ω))
        return new{R}(R.(μ), R.(α), R.(ω), mark_dist)
    end
end

"""
    Base.show(io::IO, hp::MultivariateHawkesProcess{T}) where {T<:Real}

Display the parameters of a `MultivariateHawkesProcess`.

# Arguments
- `io::IO`: Output stream.
- `hp::MultivariateHawkesProcess{T}`: The Hawkes process to display.
"""
function Base.show(io::IO, hp::MultivariateHawkesProcess{T}) where {T<:Real}
    return print(
        io,
        "MultivariateHawkesProcess\nμ = $(hp.μ)\nα = $(hp.α)\nω = $(hp.ω)\nMark distribution: $(hp.mark_dist)",
    )
end

"""
    HawkesProcess(μ, α, ω, mark_dist; check_args=true)

Construct a multivariate Hawkes process with full excitation matrix and custom mark distributions.

# Arguments
- `μ::Vector{<:Real}`: Baseline intensity for each dimension.
- `α::Matrix{<:Real}`: M×M excitation matrix where `α[d, l]` is the excitation from dimension `l` to dimension `d`.
- `ω::Vector{<:Real}`: Decay rate for each dimension.
- `mark_dist::Vector{<:PointProcessMarkDistribution}`: Mark distribution for each dimension.
- `check_args::Bool`: Whether to validate parameters (default: `true`).

# Returns
- A `MultivariateHawkesProcess` instance.

# Examples
```julia
using PointProcesses
using Distributions

# 2-dimensional Hawkes process with no marks
μ = [0.1, 0.2]
α = [0.1 0.05; 0.02 0.15]
ω = [0.5, 0.6]
hp = HawkesProcess(μ, α, ω)

# 2-dimensional Hawkes process with categorical marks
mark_dist = [Categorical([0.5, 0.5]), Categorical([0.3, 0.7])]
hp_marked = HawkesProcess(μ, α, ω, mark_dist)
```
"""
function HawkesProcess(
    μ::Vector{<:Real},
    α::Matrix{<:Real},
    ω::Vector{<:Real},
    mark_dist::Vector{<:PointProcessMarkDistribution};
    check_args::Bool=true,
)
    return MultivariateHawkesProcess(μ, α, ω, mark_dist; check_args=check_args)
end

"""
    HawkesProcess(μ, α, ω; check_args=true)

Construct a multivariate Hawkes process without additional marks.

This is equivalent to `HawkesProcess(μ, α, ω, fill(NoMarks(), length(μ)))`.

# Arguments
- `μ::Vector{<:Real}`: Baseline intensity for each dimension.
- `α::Matrix{<:Real}`: M×M excitation matrix where `α[d, l]` is the excitation from dimension `l` to dimension `d`.
- `ω::Vector{<:Real}`: Decay rate for each dimension.
- `check_args::Bool`: Whether to validate parameters (default: `true`).

# Returns
- A `MultivariateHawkesProcess` instance with `NoMarks()` for each dimension.
"""
function HawkesProcess(
    μ::Vector{<:Real}, α::Matrix{<:Real}, ω::Vector{<:Real}; check_args::Bool=true
)
    return MultivariateHawkesProcess(
        μ, α, ω, fill(NoMarks(), length(μ)); check_args=check_args
    )
end

"""
    HawkesProcess(μ, α, ω, mark_dist; check_args=true)

Construct a multivariate Hawkes process with independent marginal processes and custom mark distributions.

This creates a diagonal excitation matrix where each dimension only excites itself.
This is equivalent to `HawkesProcess(μ, diagm(α), ω, mark_dist)`.

# Arguments
- `μ::Vector{<:Real}`: Baseline intensity for each dimension.
- `α::Vector{<:Real}`: Excitation coefficient for each dimension (self-excitation only).
- `ω::Vector{<:Real}`: Decay rate for each dimension.
- `mark_dist::Vector{<:PointProcessMarkDistribution}`: Mark distribution for each dimension.
- `check_args::Bool`: Whether to validate parameters (default: `true`).

# Returns
- A `MultivariateHawkesProcess` instance with diagonal excitation matrix.
"""
# For M independent marginal processes
function HawkesProcess(
    μ::Vector{<:Real},
    α::Vector{<:Real},
    ω::Vector{<:Real},
    mark_dist::Vector{<:PointProcessMarkDistribution};
    check_args::Bool=true,
)
    return MultivariateHawkesProcess(μ, diagm(α), ω, mark_dist; check_args=check_args)
end

"""
    HawkesProcess(μ, α, ω; check_args=true)

Construct a multivariate Hawkes process with independent marginal processes and no additional marks.

This is equivalent to `HawkesProcess(μ, diagm(α), ω, fill(NoMarks(), length(μ)))`.

# Arguments
- `μ::Vector{<:Real}`: Baseline intensity for each dimension.
- `α::Vector{<:Real}`: Excitation coefficient for each dimension (self-excitation only).
- `ω::Vector{<:Real}`: Decay rate for each dimension.
- `check_args::Bool`: Whether to validate parameters (default: `true`).

# Returns
- A `MultivariateHawkesProcess` instance with diagonal excitation matrix and `NoMarks()`.
"""
function HawkesProcess(
    μ::Vector{<:Real}, α::Vector{<:Real}, ω::Vector{<:Real}; check_args::Bool=true
)
    return HawkesProcess(μ, α, ω, fill(NoMarks(), length(μ)); check_args=check_args)
end

"""
    check_args_Hawkes(μ, α, ω, mark_dist)

Validate the parameters for a multivariate Hawkes process.

Performs the following checks:
- All vectors have consistent lengths (M dimensions)
- `α` is an M×M matrix
- All `ω` values are strictly positive (required for exponential decay)
- All `μ` and `α` values are non-negative
- Warns if any `αᵢⱼ / ωⱼ >= 1` (may cause instability in simulations)

# Arguments
- `μ::Vector{<:Real}`: Baseline intensity vector of length M.
- `α::Matrix{<:Real}`: M×M excitation matrix.
- `ω::Vector{<:Real}`: Decay rate vector of length M.
- `mark_dist::Vector{<:PointProcessMarkDistribution}`: Vector of mark distributions of length M.

# Throws
- `DimensionMismatch` if any vector/matrix has inconsistent dimensions.
- `DomainError` if any parameter is negative or `ω` is non-positive.
"""
function check_args_Hawkes(
    μ::Vector{<:Real},
    α::Matrix{<:Real},
    ω::Vector{<:Real},
    mark_dist::Vector{<:PointProcessMarkDistribution},
)
    if length(μ) != length(mark_dist)
        throw(
            DimensionMismatch(
                "Number of dimensions in μ does not match number of mark distributions"
            ),
        )
    end
    if (length(μ) != size(α)[2])
        throw(DimensionMismatch("α must have size $(length(μ))×$(length(μ))"))
    end
    if (length(μ) != length(ω))
        throw(DimensionMismatch("α and ω must have the same length"))
    end
    if any(α ./ ω' .>= 1)
        @warn """HawkesProcess: There are parameters αᵢⱼ and ωⱼ with
        αᵢⱼ / ωⱼ >= 1. This may cause problems, especially in simulations."""
    end
    if any(ω .<= zero(ω))
        throw(
            DomainError(
                "ω = $ω", "HawkesProcess: All elements of ω must be strictly positive."
            ),
        )
    end
    if any(μ .< zero(μ)) || any(α .< zero(α))
        throw(
            DomainError(
                "μ = $μ, α = $α",
                "HawkesProcess: All elements of μ, α and ω must be non-negative.",
            ),
        )
    end
    return nothing
end

# AbstractMultivariateProcess interface

"""
    mark_distribution(pp::MultivariateHawkesProcess, t, h::History, d::Int)

Return the mark distribution for dimension `d` of the multivariate Hawkes process `pp`
at time `t` given history `h`.

For a multivariate Hawkes process, each dimension can have its own mark distribution.
This returns `mark_distribution(pp.mark_dist[d], t, History(h, d))`.
"""
function mark_distribution(pp::MultivariateHawkesProcess, t, h::History, d::Int)
    return mark_distribution(pp.mark_dist[d], t, History(h, d))
end
