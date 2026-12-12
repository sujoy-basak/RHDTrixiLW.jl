
using TrixiLW
using TrixiLW.Trixi
using RHDTrixiLW

TrixiLW.Enzyme.API.strictAliasing!(false)

#-------------------------------------------------------------------------------
# Physical Parameters and Equation of State
#-------------------------------------------------------------------------------

gamma = 5/3
eos = RHDTrixiLW.TM_EOS()
adjust_flux_arg = 1

equations = RHDTrixiLW.RHDEquations2D(eos, adjust_flux_arg)


#-------------------------------------------------------------------------------
# Initial Condition, etc.
#-------------------------------------------------------------------------------

function riemann2(x_, t, equations::RHDTrixiLW.RHDEquations2D)

    x = x_[1] - 0.001
    y = x_[2] - 0.001

    if x > 0.5 && y > 0.5
      rho = 0.5
      vx  = 0.5
      vy  = -0.5
      p   = 5.0
    elseif x < 0.5 && y > 0.5
      rho = 1.0
      vx  = 0.5
      vy  = 0.5
      p   = 5.0
    elseif x < 0.5 && y < 0.5
      rho = 3.0
      vx  = -0.5
      vy  = 0.5
      p   = 5.0
    else
      rho = 1.5
      vx  = -0.5
      vy  = -0.5
      p   = 5.0
    end

    prim = (rho, vx, vy, p)
    U = prim2cons(prim, equations)

    return U
end

initial_condition = riemann2

polydeg = 4

tspan = (0.0, 0.4) # (Initial time, Final time)


#-------------------------------------------------------------------------------
# Boundary Conditions
#-------------------------------------------------------------------------------

boundary_conditions = Dict( :y_neg => TrixiLW.boundary_condition_outflow,
                            :y_pos => TrixiLW.boundary_condition_outflow,
                            :x_pos => TrixiLW.boundary_condition_outflow,
                            :x_neg => TrixiLW.boundary_condition_outflow   )


#-------------------------------------------------------------------------------
# Mesh and Mapping
#-------------------------------------------------------------------------------

coordinates_min = (-0.5, -0.5)
coordinates_max = ( 1.5,  1.5)
trees_per_dimension = (2, 2)

# Create P4estMesh (with 8 x 8 trees and 16 x 16 elements (because level = 1))
mesh = P4estMesh(
    trees_per_dimension,
    polydeg = 1,
    coordinates_min = coordinates_min,
    coordinates_max = coordinates_max,
    initial_refinement_level = 9,
    periodicity = (false, false)
)


#-------------------------------------------------------------------------------
# Discretization
#-------------------------------------------------------------------------------

surface_flux = flux_lax_friedrichs

basis = LobattoLegendreBasis(polydeg)

shock_indicator = IndicatorHennemannGassner(
    equations,
    basis,
    alpha_max = 0.5,
    alpha_min = 0.001,
    alpha_smooth = true,
    variable = RHDTrixiLW.density_lorentzfactor_pressure
)

volume_integral = TrixiLW.VolumeIntegralFRShockCapturing(
    shock_indicator;
    volume_flux_fv = surface_flux,
    volume_integralFR = TrixiLW.VolumeIntegralFR(TrixiLW.LWADEnzyme())
)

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

analysis_interval = 200
analysis_callback = AnalysisCallback(semi, interval = analysis_interval)

alive_callback = AliveCallback(analysis_interval = 10)


#-------------------------------------------------------------------------------
# Output and Solution Saving
#-------------------------------------------------------------------------------

output_dir = "out_Riemann_problem_2"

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

x_interval = [-0.25, 1.25]
y_interval = [-0.25, 1.25]

amr_indicator = RHDTrixiLW.SquareIndicator(x_interval, y_interval, amr_indicator)

amr_controller = ControllerThreeLevel(
    semi,
    amr_indicator,
    base_level = 0,
    med_level = 3, med_threshold = 0.07,
    max_level = 9, max_threshold = 0.08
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

time_int_tol = 1e-8
tolerances = (; abstol = time_int_tol, reltol = time_int_tol)

dt_initial = 1e-6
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

summary_callback() # print the timer summary

return sol
