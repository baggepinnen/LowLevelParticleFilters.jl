module LowLevelParticleFiltersSeeToDeeExt

import LowLevelParticleFilters as LLPF
using SeeToDee: AbstractPartiallyLinearIntegrator, partially_linear_form

LLPF.provides_directions(::AbstractPartiallyLinearIntegrator) = true
LLPF.default_Ts(integ::AbstractPartiallyLinearIntegrator) = integ.Ts

function LLPF.check_dynamics(integ::AbstractPartiallyLinearIntegrator, AUGD, nw, Ts)
    (; Bw, W) = integ.model
    isapprox(Ts, integ.Ts; rtol = 1e-6) || throw(ArgumentError("The sample interval of the filter, $Ts, must be equal to that of the integrator, $(integ.Ts)."))
    has_noise_input = !(Bw === W === nothing)
    if AUGD
        has_noise_input || throw(ArgumentError("Augmented dynamics require an integrator with a noise input, provide Bw or W when creating the integrator."))
        for (M, n) in ((Bw, 2), (W, 1))
            M isa AbstractMatrix && size(M, n) != nw && throw(ArgumentError("The noise input of the integrator has dimension $(size(M, n)), but R1 is of dimension $nw."))
        end
    else
        has_noise_input && throw(ArgumentError("An integrator with a noise input requires augmented dynamics, DirectionalMUKF{false,true}(...)."))
    end
    nothing
end

_offset(::Nothing) = 0
_offset(c) = c

function LLPF.evaluate_dynamics(integ::AbstractPartiallyLinearIntegrator, ::Val{false}, u, p, t)
    (; A, B, c, V, d) = partially_linear_form(integ, u, p, t)
    LLPF.PartiallyLinearDynamics(A, B, (x, u, p, t) -> d(V'x), _offset(c)), V
end

function LLPF.evaluate_dynamics(integ::AbstractPartiallyLinearIntegrator, ::Val{true}, u, p, t)
    (; A, B, c, Bw, V, W, d) = partially_linear_form(integ, u, p, t)
    if W === nothing # The noise does not enter the nonlinear function
        return LLPF.PartiallyLinearDynamics(A, B, (x, u, p, t, w) -> d(V'x), _offset(c); Bw), [V; zero(Bw'V)]
    end
    LLPF.PartiallyLinearDynamics(A, B, (x, u, p, t, w) -> d(V'x + W'w), _offset(c); Bw), [V; W]
end

end # module
