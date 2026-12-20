from amigo.fem import (
    Mesh,
    Problem,
    Space,
    FunctionSpace,
    SolutionSpace,
    SolutionKind,
    build_grid,
)
import amigo as am
import numpy as np
import argparse


def generate_mesh():
    import gmsh

    # Before using any functions in the Python API, Gmsh must be initialized:
    gmsh.initialize()

    # Next we add a new model named "t1" (if gmsh.model.add() is not called a new
    # unnamed model will be created on the fly, if necessary):
    gmsh.model.add("plate")

    # Mesh refinement
    lc = 0.025

    # Geometry definition
    Lx = 3.0  # plate size
    Ly = 1.0

    # Geometry points rectangle
    gmsh.model.geo.addPoint(-0.5 * Lx, -0.5 * Ly, 0, lc, 1)
    gmsh.model.geo.addPoint(0.5 * Lx, -0.5 * Ly, 0, lc, 2)
    gmsh.model.geo.addPoint(0.5 * Lx, 0.5 * Ly, 0, lc, 3)
    gmsh.model.geo.addPoint(-0.5 * Lx, 0.5 * Ly, 0, lc, 4)

    # Define lines for the rectangle
    gmsh.model.geo.addLine(1, 2, 1)
    gmsh.model.geo.addLine(2, 3, 2)
    gmsh.model.geo.addLine(3, 4, 3)
    gmsh.model.geo.addLine(4, 1, 4)

    # Define curve loop for the rectangle
    gmsh.model.geo.addCurveLoop([1, 2, 3, 4], 1, reorient=True)

    # Define surface
    gmsh.model.geo.addPlaneSurface([1], 1)

    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(2)

    gmsh.write("plate.inp")
    gmsh.finalize()


def potential_plane_stress(geo, soln=None, data=None):
    """Strain energy density (integrand of TPE equation)"""

    t = data["t"].value

    # Displacement gradients in physical space
    ux, uy = soln["u"].grad
    vx, vy = soln["v"].grad

    # Strain components
    exx = ux
    eyy = vy
    exy = uy + vx

    # Material properties (hardcoded or pull from data)
    E = 1.0 * t
    nu = 0.3
    c = E / (1.0 - nu**2)  # poisson's ratio

    # Constitutive matrix C acting on [e11, e22, e12]
    # W = 0.5 * eT C e
    W = 0.5 * c * (exx**2 + eyy**2 + 2.0 * nu * exx * eyy + 0.5 * (1.0 - nu) * exy**2)

    return W


def potential_traction(geo, soln=None, data=None):
    """External Work Line integral integrand"""
    u = soln["u"].value
    v = soln["v"].value
    # traction force for element
    # W = uT t
    tx = 0
    ty = -1

    W = u * tx + v * ty
    return -W


def output_function(geo, soln=None, data=None):
    outputs = {}
    outputs["volume"] = data["t"].value
    outputs["strain_energy"] = potential_plane_stress(geo, soln=soln, data=data)
    return outputs


def field_output(geo, soln=None, data=None):
    # t = data["t"].value

    # Displacement gradients in physical space
    ux, uy = soln["u"].grad
    vx, vy = soln["v"].grad

    # Strain components
    exx = ux
    eyy = vy
    exy = uy + vx

    # Material properties (hardcoded or pull from data)
    E = 1.0
    nu = 0.3
    c = E / (1.0 - nu**2)  # poisson's ratio

    sxx = c * (exx + nu * eyy)
    syy = c * (eyy + nu * exx)
    sxy = 0.5 * (1.0 - nu) * c * exy

    vm = am.sqrt(sxx**2 + syy**2 - sxx * syy + 3 * sxy**2)

    outputs = {"vonMises": vm}

    return outputs


parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
parser.add_argument(
    "--generate_mesh",
    dest="generate_mesh",
    action="store_true",
    default=False,
    help="Generate mesh",
)
args = parser.parse_args()

if args.generate_mesh:
    generate_mesh()


# H1 function space
H1 = FunctionSpace(func_space=Space.H1, degree=1)

# Solution spaces
geo_space = SolutionSpace({"coordinates": {("x", "y"): H1}}, kind=SolutionKind.DATA)
soln_space = SolutionSpace({"displacement": {("u", "v"): H1}}, kind=SolutionKind.INPUT)
data_space = SolutionSpace({"thickness": {"t": H1}}, kind=SolutionKind.DATA)

# Set the spaces
spaces = {"soln": soln_space, "data": data_space}

mesh = Mesh("plate.inp")
problem = Problem("plane_stress_module", mesh, geo_space, spaces)

problem.add_integrand("plane_stress", ["SURFACE1"], potential_plane_stress)
problem.add_integrand("traction", ["LINE2"], potential_traction)

# Apply the boundary conditions
lines = ["LINE4"]
problem.add_boundary_condition("dirichlet", ["u", "v"], lines)

# Add the integrated outputs
output_names = ["strain_energy", "volume"]
problem.add_integrated_output(
    "integrated_output", ["SURFACE1"], output_names, output_function
)

domains = ["SURFACE1"]
L2 = FunctionSpace(func_space=Space.L2, degree=0)
output_space = SolutionSpace({"output": {"vonMises": L2}}, kind=SolutionKind.OUTPUT)
problem.add_field_output("vonMises", output_space, domains, field_output)

model = problem.create_model()
if args.build:
    model.build_module()

model.initialize()

# Set the thickness values
data = model.get_data_vector()
data["thickness.t"] = 1.0

solver = am.SimpleSolver(model)
solver.solve()

x = solver.get_solution()

# Compute the output
out1 = model.create_output_vector()
model.compute_output(x, out1)

# Compute the derivative
dfdx, of_map, wrt_map = solver.compute_derivatives(
    of=["integrated_output.volume", "integrated_output.strain_energy"],
    wrt=["thickness.t"],
)

# Extract the derivatives
dVdt = dfdx[of_map["integrated_output.volume"], wrt_map["thickness.t"]]
dUdt = dfdx[of_map["integrated_output.strain_energy"], wrt_map["thickness.t"]]

# Now prepare to perturb the solution
dh = 5e-7
shape = data["thickness.t"].shape
dt = np.ones(shape=shape)  #  np.random.uniform(size=np.prod(shape)).reshape(shape)

# Compute the result using
Vans = np.dot(dVdt, dt)
Uans = np.dot(dUdt, dt)

# Reset the data
data["thickness.t"] += dh * dt

# Re-solve
solver.solve()

# Now re-compute the output
out2 = model.create_output_vector()
model.compute_output(x, out2)

Vfd = ((out2["integrated_output.volume"] - out1["integrated_output.volume"]) / dh)[0]
Ufd = (
    (out2["integrated_output.strain_energy"] - out1["integrated_output.strain_energy"])
    / dh
)[0]

print(f"FD: {Vfd:15.8e} Ans: {Vans:15.8e}  Err: {(Vans - Vfd) / Vfd:15.8e}")
print(f"FD: {Ufd:15.8e} Ans: {Uans:15.8e}  Err: {(Uans - Ufd) / Ufd:15.8e}")

# Show the solution
u = x["displacement.u"]
v = x["displacement.v"]

# Plot the solution
grid = build_grid(problem, "u", x)
grid.plot(scalars="u", cmap="coolwarm", show_edges=True)
