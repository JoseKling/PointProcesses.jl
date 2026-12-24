"""
    PoissonProcess{R}

Homogeneous temporal Poisson process with arbitrary mark distribution.

# Fields

- `λ::Vector{R}`: ground intensity.
- `mark_dists::Vector{PointProcessMarkDistribution}`: mark distribution.

# Constructor

    PoissonProcess(λ, mark_dists)
"""
struct PoissonProcess{R<:Real} <: AbstractPointProcess
    λ::Vector{R}
    mark_dists::Vector{<:PointProcessMarkDistribution}

    function PoissonProcess(
        λ::AbstractVector{R},
        mark_dists::AbstractVector{<:PointProcessMarkDistribution};
        check_args=true,
    ) where {R<:Real}
        if check_args
            if length(λ) != length(mark_dists)
                throw(
                    DimensionMismatch(
                        "λ and `mark_dists` must have the same number of elements"
                    ),
                )
            end
            if any(λ .< 0)
                throw(DomainError(λ, "All elements of λ must be non-negative"))
            end
        end
        return new{R}(λ, mark_dists)
    end
end

function PoissonProcess(λ::AbstractVector{R}; check_args=true) where {R<:Real}
    return PoissonProcess(λ, [NoMarks() for _ in eachindex(λ)]; check_args=check_args)
end

function PoissonProcess(λ::Real, mark_dist::PointProcessMarkDistribution; check_args=true)
    return PoissonProcess([λ], [mark_dist]; check_args=check_args)
end

function PoissonProcess(λ::Real; check_args=true)
    return PoissonProcess([λ], [NoMarks()]; check_args=check_args)
end

PoissonProcess() = PoissonProcess(1.0)

function Base.show(io::IO, pp::PoissonProcess)
    λ_str = string(pp.λ)
    mark_dists_str = join([string(typeof(md)) for md in pp.mark_dists], ", ")
    return print(io, "PoissonProcess($λ_str, [$mark_dists_str])")
end

ground_intensity(pp::PoissonProcess, t, d::Int, h::History) = pp.λ[d]

function ground_intensity_bound(
    pp::PoissonProcess{R}, ::T, d::Int, ::History
) where {R,T<:Real}
    U = promote_type(R, T)
    B = U(pp.λ[d])
    L = typemax(U)
    return (B, L)
end

function integrated_ground_intensity(pp::PoissonProcess, a, b, d::Int, h::History)
    return pp.λ[d] * (b - a)
end

# """
#     MultivariatePoissonProcessPrior{R1,R2}

# Gamma prior on all the event rates of a `MultivariatePoissonProcess`.

# # Fields

# - `α::Vector{R1}`
# - `β::R2`
# """
# struct MultivariatePoissonProcessPrior{R1<:Real,R2<:Real}
#     α::Vector{R1}
#     β::R2
# end

# function DensityInterface.logdensityof(
#     prior::MultivariatePoissonProcessPrior, pp::MultivariatePoissonProcess
# )
#     return sum(
#         logdensityof(Gamma(prior.α[d], inv(prior.β); check_args=false), pp.processes[d].λ)
#         for d in 1:ndims(pp)
#     )
# end
