using TrixiLW
using TrixiLW.Trixi
using RHDTrixiLW

TrixiLW.Enzyme.API.strictAliasing!(false)

#-------------------------------------------------------------------------------
# Physical Parameters and Equation of State
#-------------------------------------------------------------------------------

gamma = 4 / 3  # Needed for ID-EOS

# Select the EOS. Options: ID_EOS(gamma), TM_EOS(), RC_EOS(), IP_EOS()
eos = RHDTrixiLW.RC_EOS()

adjust_flux_arg = 0 # 1: Scale the flux arguments; 0: No scaling (preferable with AD)

equations = RHDTrixiLW.RHDEquations2D(eos, adjust_flux_arg)


#-------------------------------------------------------------------------------
# Initial Condition, Exact Solution, etc.
#-------------------------------------------------------------------------------

function sinusoidal_smooth(x_, t, equations::RHDTrixiLW.RHDEquations2D)
    rho = 1.0 + 0.999 * sin(2 * pi * (x_[1] - 0.99 * t / sqrt(2) + x_[2] - 0.99 * t / sqrt(2)))

    vx = 0.99 / sqrt(2)
    vy = 0.99 / sqrt(2)
    p  = 0.01

    prim = (rho, vx, vy, p)
    U = prim2cons(prim, equations)

    return U
end

# exact_sinusoidal_smooth(x_, t, equations)= sinusoidal_smooth(
#         (x_[1] - 0.99 * t / sqrt(2), x_[2] - 0.99 * t / sqrt(2)), equations)

initial_condition = sinusoidal_smooth

polydeg = 4

tspan = (0.0, 2.0) # (Initial time, Final time)


#-------------------------------------------------------------------------------
# Boundary Conditions
#-------------------------------------------------------------------------------

boundary_conditions = Dict(
    :y_neg => BoundaryConditionDirichlet(initial_condition),
    :y_pos => BoundaryConditionDirichlet(initial_condition),
    :x_pos => BoundaryConditionDirichlet(initial_condition),
    :x_neg => BoundaryConditionDirichlet(initial_condition)
)


#-------------------------------------------------------------------------------
# Mesh and Mapping
#-------------------------------------------------------------------------------

function mapping(xi, eta)
    # Map from [-1, 1] to [0, 1]
    ξ = 0.5 * (xi + 1)
    η = 0.5 * (eta + 1)

    # Add smooth curvature within the [0, 1] domain
    y = η + 0.1 * cos(pi * ξ) * cos(0.5 * pi * η)
    x = ξ + 0.1 * cos(0.5 * pi * ξ) * cos(2 * pi * y)

    return SVector(x, y)
end

trees_per_dimension = (1, 1)

mesh = P4estMesh(
    trees_per_dimension,
    polydeg = polydeg,
    mapping = mapping,
    initial_refinement_level = 3,
    periodicity = (false, false)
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
    boundary_conditions = boundary_conditions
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

analysis_interval = 100
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = 50)


#-------------------------------------------------------------------------------
# Output and Solution Saving
#-------------------------------------------------------------------------------

output_dir = "out_SinusoidalSmooth_test"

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
    interval = 500,
    save_initial_solution = true,
    save_final_solution = true,
    solution_variables = RHDTrixiLW.cons2prim,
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
    base_level = 2,
    med_level = 3, med_threshold = 0.005,
    max_level = 5, max_threshold = 0.01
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
cfl_number = 0.02


#-------------------------------------------------------------------------------
# Run Simulation
#-------------------------------------------------------------------------------

callbacks = (
    analysis_callback,
    alive_callback,
    save_solution,
    summary_callback,
    # amr_callback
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