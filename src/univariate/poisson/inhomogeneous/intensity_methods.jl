#=
Optimized methods for specific intensity function types.

These provide analytical solutions for bounds and integrals where possible.
=#

## PolynomialIntensity optimizations

#=
Analytical integral for polynomial intensity functions with identity link.
For log link, we use numerical integration.
=#
function integrated_intensity(
    f::PolynomialIntensity{R}, lb::T, ub::T, config::IntegrationConfig
) where {R,T}
    U = promote_type(R, T)
    if f.link === :identity
        result = zero(U)
        for (i, coef) in enumerate(f.coefficients)
            power = i
            result += coef * (ub^power - lb^power) / power
        end
        return result
    else
        integrand(t, p) = f(t)
        prob = IntegralProblem(integrand, (lb, ub))
        integral = solve(
            prob,
            config.solver;
            abstol=config.abstol,
            reltol=config.reltol,
            maxiters=config.maxiters,
        )
        return convert(U, integral.u)
    end
end

#=
Upper bound for polynomial intensity over an interval.

For polynomials, we sample densely and add a margin.
=#
function intensity_bound(
    f::PolynomialIntensity{R},
    t::T;
    lookahead::T=one(T),
    n_samples::Int=10 * length(f.coefficients),
) where {R,T}
    U = promote_type(R, T)
    ts = range(t, t + lookahead; length=n_samples)
    max_val = maximum(f(ti) for ti in ts)
    return (U(max_val * 1.1), U(lookahead))
end

function intensity_bound(
    f::PolynomialIntensity{R},
    t::T,
    h::UnivariateHistory;
    lookahead_factor::Real=1 / 100,
    n_samples::Int=10 * length(f.coefficients),
) where {R,T}
    dur = duration(h)             # or max_time(h) - min_time(h)
    lookahead = T(lookahead_factor * dur)
    return intensity_bound(f, t; lookahead=lookahead, n_samples=n_samples)
end

## ExponentialIntensity optimizations

#=
`expm1(x) / x`, accurate near `x = 0`. The series branch avoids `0 / 0` and keeps the
function smooth for automatic differentiation (the comparison only looks at the value).
=#
exprel(x) = abs(x) < 1e-5 ? 1 + x / 2 + x^2 / 6 : expm1(x) / x

#=
Analytical integral for exponential intensity:
∫ a*exp(b*t) dt over [lb, ub] = a * exp(b*lb) * (exp(b*(ub-lb)) - 1) / b
                              = a * exp(b*ub) * (1 - exp(-b*(ub-lb))) / b.
Written with `exprel` so that it stays accurate when `b*(ub-lb)` is small, even if
`b*lb` is not (e.g. a tiny `b` with times given as Unix timestamps). The exponential is
factored out at the endpoint where it is largest, so the argument of `exprel` is never
positive: otherwise `exp` could underflow to 0 while `exprel` overflows, giving 0 * Inf.
=#
function integrated_intensity(
    f::ExponentialIntensity{R}, lb::T, ub::T, config::IntegrationConfig
) where {R,T}
    U = promote_type(R, T)
    Δ = ub - lb
    if f.b * Δ >= 0
        return U(f.a * exp(f.b * ub) * Δ * exprel(-f.b * Δ))
    else
        return U(f.a * exp(f.b * lb) * Δ * exprel(f.b * Δ))
    end
end

#=
Upper bound for exponential intensity.

The intensity is monotonic, so its maximum over [t, t + lookahead] is at the right
endpoint if b >= 0 and at the left endpoint if b < 0.
=#
function intensity_bound(f::ExponentialIntensity{R}, t::T; lookahead::T=one(T)) where {R,T}
    U = promote_type(R, T)
    margin = U(1.05)
    B = (f.b >= 0 ? f(t + lookahead) : f(t)) * margin
    return (U(B), U(lookahead))
end

function intensity_bound(
    f::ExponentialIntensity{R}, t::T, h::UnivariateHistory; lookahead_factor::Real=1 / 100
) where {R,T}
    dur = duration(h)
    lookahead = T(lookahead_factor * dur)
    return intensity_bound(f, t; lookahead=lookahead)
end

## SinusoidalIntensity optimizations

#=
Analytical integral for sinusoidal intensity: ∫ (a + b*sin(ω*t + φ)) dt
=#
function integrated_intensity(
    f::SinusoidalIntensity{R}, lb::T, ub::T, config::IntegrationConfig
) where {R,T}
    U = promote_type(R, T)
    linear_part = f.a * (ub - lb)
    if abs(f.ω) < 1e-10
        sin_part = f.b * sin(f.φ) * (ub - lb)
    else
        sin_part = -(f.b / f.ω) * (cos(f.ω * ub + f.φ) - cos(f.ω * lb + f.φ))
    end
    return U(linear_part + sin_part)
end

#=
Upper bound for sinusoidal intensity.

Maximum is a + |b| (when sin = 1 if b > 0, or sin = -1 if b < 0).
=#
function intensity_bound(f::SinusoidalIntensity{R}, t::T, h::UnivariateHistory) where {R,T}
    U = promote_type(R, T)
    B = U(f.a + abs(f.b))
    L = typemax(U)  # Bound holds for all time
    return (B, L)
end

## PiecewiseConstantIntensity optimizations

#=
The intensity is zero outside [breakpoints[1], breakpoints[end]), so the integration
interval is first clipped to that range.
=#
function integrated_intensity(
    f::PiecewiseConstantIntensity{R}, lb::T, ub::T, config::IntegrationConfig
) where {R,T}
    U = promote_type(R, T)
    if ub < lb
        return -integrated_intensity(f, ub, lb, config)
    end
    bp = f.breakpoints
    a = max(lb, bp[1])
    b = min(ub, bp[end])
    if a >= b
        return zero(U)
    end

    # bp[1] <= a < bp[end], so 1 <= i <= length(f.rates).
    i = searchsortedlast(bp, a)
    # b may equal bp[end], in which case searchsortedlast returns length(bp).
    j = min(searchsortedlast(bp, b), length(f.rates))

    if i == j
        return U(f.rates[i] * (b - a))
    end
    integral = f.rates[i] * (bp[i + 1] - a)
    for k in (i + 1):(j - 1)
        integral += f.rates[k] * (bp[k + 1] - bp[k])
    end
    integral += f.rates[j] * (b - bp[j])
    return U(integral)
end

function intensity_bound(
    f::PiecewiseConstantIntensity{R}, t::T, h::UnivariateHistory
) where {R,T}
    U = promote_type(R, T)
    idx = searchsortedlast(f.breakpoints, t)

    if idx == 0
        # Before the first breakpoint the intensity is zero until breakpoints[1].
        return (zero(U), U(f.breakpoints[1] - t))
    elseif idx >= length(f.breakpoints)
        # After the last breakpoint the intensity is zero forever.
        return (zero(U), typemax(U))
    end

    # Return current rate (exact) and time to next breakpoint.
    # This avoids rejections in Ogata's algorithm within constant pieces.
    current_rate = U(f.rates[idx])
    time_to_next_breakpoint = U(f.breakpoints[idx + 1] - t)

    return (current_rate, time_to_next_breakpoint)
end

## LinearCovariateIntensity

function integrated_intensity(
    f::LinearCovariateIntensity, lb::T, ub::T, config::IntegrationConfig
) where {T}
    integrand(t, p) = f(t)
    prob = IntegralProblem(integrand, (lb, ub))  # 1D
    integral = solve(
        prob,
        config.solver;
        abstol=config.abstol,
        reltol=config.reltol,
        maxiters=config.maxiters,
    )
    return integral.u
end

function intensity_bound(
    f::LinearCovariateIntensity{R}, t::T; lookahead::T=one(T), n_samples::Int=100
) where {R,T}
    U = promote_type(R, T)
    ts = range(t, t + lookahead; length=n_samples)
    max_intensity = maximum(f(ti) for ti in ts)
    return (U(max_intensity * 1.1), U(lookahead))
end

function intensity_bound(
    f::LinearCovariateIntensity{R},
    t::T,
    h::UnivariateHistory;
    lookahead_factor::Real=1 / 100,
    n_samples::Int=100,
) where {R,T}
    dur = duration(h)
    lookahead = T(lookahead_factor * dur)
    return intensity_bound(f, t; lookahead=lookahead, n_samples=n_samples)
end

## Generic fallback for custom functions

# Numerical integral for arbitrary callable intensity functions.
function integrated_intensity(f::F, lb::T, ub::T, config::IntegrationConfig) where {F,T}
    integrand(t, p) = f(t)
    prob = IntegralProblem(integrand, (lb, ub))  # 1D
    integral = solve(
        prob,
        config.solver;
        abstol=config.abstol,
        reltol=config.reltol,
        maxiters=config.maxiters,
    )
    return integral.u
end

# Numerical bound for arbitrary callable intensity functions.
function intensity_bound(f::F, t::T; lookahead::T=one(T), n_samples::Int=100) where {F,T}
    ts = range(t, t + lookahead; length=n_samples)
    max_intensity = maximum(f(ti) for ti in ts)
    U = promote_type(typeof(max_intensity), T)
    return (U(max_intensity * 1.1), U(lookahead))
end

function intensity_bound(
    f::F, t::T, h::UnivariateHistory; lookahead_factor::Real=1 / 100, n_samples::Int=100
) where {F,T}
    dur = duration(h)
    lookahead = T(lookahead_factor * dur)
    return intensity_bound(f, t; lookahead=lookahead, n_samples=n_samples)
end
