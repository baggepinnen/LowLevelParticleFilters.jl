"""
    SignalNames(; x, u, y, name)

A structure representing the names of the signals in a system.

- `x::Vector{String}`: Names of the state variables
- `u::Vector{String}`: Names of the input variables
- `y::Vector{String}`: Names of the output variables
- `name::String`: Name of the system

The names are used as labels when plotting filtering and smoothing solutions. A `SignalNames` object is passed to a filter constructor using the keyword argument `names`. The plot recipes of Kalman-type filtering and smoothing solutions also accept the keyword argument `names`, e.g., `plot(sol; names)`. The system name is prepended to the labels of the estimated signals, which distinguishes several solutions plotted in the same figure.

# Example
```julia
names = SignalNames(x = ["p", "v"], u = ["F"], y = ["p"], name = "KF")
kf = KalmanFilter(A, B, C, D, R1, R2, d0; names)
sol = forward_trajectory(kf, u, y)
plot(sol)
```
"""
@kwdef struct SignalNames
    x::Vector{String} = [""]
    u::Vector{String} = [""]
    y::Vector{String} = [""]
    name::String
end

"""
    SignalNames(sn::SignalNames, name)

Copy the `SignalNames` structure and change the name of the system.
"""
SignalNames(sn::SignalNames, name) = SignalNames(sn.x, sn.u, sn.y, name)

function default_names(nx, nu, ny, name="")
    x = ["x$i" for i in 1:nx]
    u = ["u$i" for i in 1:nu]
    y = ["y$i" for i in 1:ny]
    SignalNames(x, u, y, string(name))
end

