
using TrixiLW
using TrixiLW.Trixi
using RHDTrixiLW

TrixiLW.Enzyme.API.strictAliasing!(false)

#-------------------------------------------------------------------------------
# Physical Parameters and Equation of State
#-------------------------------------------------------------------------------

gamma = 5/3
eos = RHDTrixiLW.RC_EOS()
adjust_flux_arg = 1

equations = RHDTrixiLW.RHDEquations2D(eos, adjust_flux_arg)


#-------------------------------------------------------------------------------
# Initial Condition, etc.
#-------------------------------------------------------------------------------

function kh_instability(x_, t, equations::RHDTrixiLW.RHDEquations2D)
   vs = 0.5
   a = 0.01
   η0 = 0.1
   σ = 0.1
   ρ0 = 0.505
   ρ1 = 0.495

   x = x_[1]
   y = x_[2]
   if x > 0
      vx = η0*vs*sin(2*pi*y)*exp(-(x-0.5)^2/σ)
      vy = vs*tanh((x-0.5)/a)
      rho = ρ0 + ρ1*tanh((x-0.5)/a)
   else
      vx = -η0*vs*sin(2*pi*y)*exp(-(x+0.5)^2/σ)
      vy = -vs*tanh((x+0.5)/a)
      rho = ρ0 - ρ1*tanh((x+0.5)/a)
   end
   p = 1.0
   prim = (rho, vx, vy, p)
   U = prim2cons(prim, equations)
   return U
end

initial_condition = kh_instability

polydeg = 4

tspan = (0.0, 3.0) # (Initial time, Final time)

#-------------------------------------------------------------------------------
# Mesh and Mapping
#-------------------------------------------------------------------------------

coordinates_min = (-1.0, -0.5)
coordinates_max = (1.0, 0.5)
trees_per_dimension = (2, 1)


mesh = P4estMesh(
    trees_per_dimension,
    polydeg = 1,
    coordinates_min = coordinates_min,
    coordinates_max = coordinates_max,
    initial_refinement_level = 8,
    periodicity = (true, true)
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
    solver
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

output_dir = "out_Kelvin_Helmholtz_instability"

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
    interval = 5000,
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
    base_level = 0,
    med_level = 4, med_threshold = 0.07,
    max_level = 8, max_threshold = 0.1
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
    time_step_computation = TrixiLW.Adaptive(),
    # time_step_computation = TrixiLW.CFLBased(cfl_number),
    limiters = (; stage_limiter!)
)

summary_callback() # print the timer summary

return sol
