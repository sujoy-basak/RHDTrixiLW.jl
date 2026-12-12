using TrixiLW
using TrixiLW.Trixi
using RHDTrixiLW

TrixiLW.Enzyme.API.strictAliasing!(false)

#-------------------------------------------------------------------------------
# Physical Parameters and Equation of State
#-------------------------------------------------------------------------------

gamma = 5 / 3 # Needed for ID-EOS

# Select the EOS. Options: ID_EOS(gamma), TM_EOS(), RC_EOS(), IP_EOS()
eos = RHDTrixiLW.ID_EOS(gamma)

adjust_flux_arg = 0 # 1: Scale the flux arguments; 0: No scaling (preferably with AD)

equations = RHDTrixiLW.RHDEquations2D(eos, adjust_flux_arg)


#-------------------------------------------------------------------------------
# Exact Solution, Initial Condition, etc.
#-------------------------------------------------------------------------------

function isentropic_vortex(x_, t, equations::RHDTrixiLW.RHDEquations2D)
    x = x_[1]
    y = x_[2]

    γ = equations.eos.gamma

    @assert γ == 5 / 3 "Adiabatic index for isentropic vortex is not 5/3"

    w = 0.5 * sqrt(2)
    epsc = 5.0
    c1 = ((γ - 1) * epsc^2) / (γ * 8 * pi^2)
    lf = 1 / (sqrt(1 - w^2))

    ss = (lf - 1) * (x + y) / 2
    xs = x + ss
    ys = y + ss
    r2 = xs^2 + ys^2

    ss2 = c1 * exp(1 - r2)
    c2 = (2 * γ * ss2) / (2 * γ - 1 - γ * ss2)
    f = sqrt(c2 / (1 + c2 * r2))

    rho = (1 - ss2)^(1 / (γ - 1))
    vxs = -ys * f
    vys = xs * f
    p = rho^γ

    ss3 = (1 / (1 - w * (vxs + vys) / sqrt(2)))
    ss4 = w / sqrt(2) - lf * w^2 * (vxs + vys) / (2 * (lf + 1))
    vx = ss3 * (vxs / lf - ss4)
    vy = ss3 * (vys / lf - ss4)

    prim = (rho, vx, vy, p)
    U = prim2cons(prim, equations)

    return U
end

# exact_isentropic_vortex(x, t, equations) = isentropic_vortex(x, equations) # Assuming final time is 80

initial_condition = isentropic_vortex

polydeg = 4

tspan = (0.0, 80.0) # (Initial time, Final time)


#-------------------------------------------------------------------------------
# Boundary Conditions
#-------------------------------------------------------------------------------

# boundary_conditions = Dict(
#     :y_neg => BoundaryConditionDirichlet(initial_condition),
#     :y_pos => BoundaryConditionDirichlet(initial_condition),
#     :x_pos => BoundaryConditionDirichlet(initial_condition),
#     :x_neg => BoundaryConditionDirichlet(initial_condition)
# )


#-------------------------------------------------------------------------------
# Mesh and Mapping
#-------------------------------------------------------------------------------

Lx() = 0.1

function mapping_henneman_isentropic(ξ_, η_)
    ξ, η = 0.5 * (ξ_ + 1), 0.5 * (η_ + 1.0)

    Ax = Ay = Lx_ = Ly = Lx()

    x = ξ * Lx_ - Ax * Ly * sinpi(2 * η)
    y = η * Ly + Ay * Lx_ * sinpi(2 * ξ)

    return (400 * x - 20, 400 * y - 20)
end

trees_per_dimension = (2, 2)

mesh = P4estMesh(
    trees_per_dimension,
    polydeg = polydeg,
    mapping = mapping_henneman_isentropic,
    initial_refinement_level = 5,
    periodicity = (true, true)
)


#-------------------------------------------------------------------------------
# Discretization
#-------------------------------------------------------------------------------

surface_flux = flux_lax_friedrichs

basis = LobattoLegendreBasis(polydeg)

# Options:
#   VolumeIntegralFR(TrixiLW.LWADEnzyme()) : AD with Enzyme
#   VolumeIntegralFR()                     : Without AD
volume_integral = TrixiLW.VolumeIntegralFR(TrixiLW.LWADEnzyme())

solver = DGSEM(
    polydeg = polydeg,
    surface_flux = surface_flux,
    volume_integral = volume_integral
)

semi = TrixiLW.SemidiscretizationHyperbolic(
    mesh,
    get_time_discretization(solver),
    equations,
    initial_condition,
    solver,
    # boundary_conditions = boundary_conditions
)

lw_update = TrixiLW.semidiscretize(
    semi,
    get_time_discretization(solver),
    tspan
)


#-------------------------------------------------------------------------------
# Callbacks
#-------------------------------------------------------------------------------

summary_callback = SummaryCallback()

analysis_interval = 200
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = 10)


#-------------------------------------------------------------------------------
# Output and Solution Saving
#-------------------------------------------------------------------------------

output_dir = "out_IsentropicVortex_test"

if isdir(output_dir)
    rm(output_dir; recursive = true)
end

mkpath(output_dir)

# Save this script itself
this_script = @__FILE__
script_basename = basename(this_script)
destination = joinpath(output_dir, script_basename)

cp(this_script, destination; force = true)

save_solution = SaveSolutionCallback(
    interval = 100,
    save_initial_solution = true,
    save_final_solution = true,
    solution_variables = RHDTrixiLW.cons2cons,
    output_directory = output_dir
)


#-------------------------------------------------------------------------------
# Adaptive Mesh Refinement (AMR)
#-------------------------------------------------------------------------------

amr_indicator = IndicatorLöhner(
    semi,
    variable = RHDTrixiLW.density_lorentzfactor_pressure
)

amr_controller = ControllerThreeLevel(
    semi,
    amr_indicator,
    base_level = 0,
    med_level = 2, med_threshold = 0.1,
    max_level = 5, max_threshold = 0.2
)

amr_callback = AMRCallback(
    semi,
    amr_controller,
    interval = 1,
    adapt_initial_condition = true,
    adapt_initial_condition_only_refine = true
)


#-------------------------------------------------------------------------------
# Limiter and Time-Stepping Parameters
#-------------------------------------------------------------------------------

stage_limiter! = PositivityPreservingLimiterZhangShu(
    thresholds = (1.0e-6, 1.0e-6),
    variables = (RHDTrixiLW.get_rdensity, RHDTrixiLW.get_q)
)

time_int_tol = 1.0e-8
tolerances = (; abstol = time_int_tol, reltol = time_int_tol)

dt_initial = 1.0e-6
cfl_number = 0.4


#-------------------------------------------------------------------------------
# Run Simulation
#-------------------------------------------------------------------------------

callbacks = (
    analysis_callback,
    alive_callback,
    save_solution,
    summary_callback,
    amr_callback
)

sol = TrixiLW.solve_lwfr(
    lw_update,
    callbacks,
    dt_initial,
    tolerances,
    # time_step_computation = TrixiLW.Adaptive(),
    time_step_computation = TrixiLW.CFLBased(cfl_number),
    limiters = (; stage_limiter!)
)

summary_callback() # Print the timer summary

return sol