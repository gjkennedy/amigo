import numpy as np
from amigo.fem import (
    Problem,
    Mesh,
    FunctionSpace,
    Space,
    SolutionSpace,
    SolutionKind,
    build_grid,
)
import amigo as am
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


def weak_thermal(geo, therm=None, test_therm=None):
    x = geo["x"].value
    y = geo["y"].value

    t = therm["temp"].value
    tx, ty = therm["temp"].grad

    dt = test_therm["temp"].value
    dtx, dty = test_therm["temp"].grad

    kappa0 = 10
    beta = 1
    t0 = 100

    # kappa = kappa0 - beta * t * am.exp(-t0 / t)
    kappa = 1.0

    f = (1 - x**2) * (1 - y**2)

    return kappa * (tx * dtx + ty * dty) - f * dt


def weak_plane_stress(geo, data=None, disp=None, test_disp=None, therm=None):
    t = data["t"].value
    temp = therm["temp"].value

    # Displacement gradients in physical space
    ux, uy = disp["u"].grad
    vx, vy = disp["v"].grad

    # Displacement gradients in physical space
    dux, duy = test_disp["u"].grad
    dvx, dvy = test_disp["v"].grad

    # Strain components
    exx = ux
    eyy = vy
    exy = uy + vx

    # Test gradient components
    dexx = dux
    deyy = dvy
    dexy = duy + dvx

    # Material properties (hardcoded or pull from data)
    E = 1.0 * t
    nu = 0.3
    D = E / (1.0 - nu**2)  # poisson's ratio
    alpha = 1e-4  # CTE

    # Constitutive matrix C acting on [e11, e22, e12]
    W = D * (exx * dexx + eyy * deyy)
    W = W + nu * D * (exx * deyy + eyy * dexx)
    W = W + 0.5 * (1.0 - nu) * D * exy * dexy

    sxx = alpha * D * (1.0 + nu) * temp
    syy = alpha * D * (1.0 + nu) * temp

    W = W - (dexx * sxx + deyy * syy)

    return W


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
disp_space = SolutionSpace({"displacement": {("u", "v"): H1}}, kind=SolutionKind.INPUT)
therm_space = SolutionSpace({"temperature": {"temp": H1}}, kind=SolutionKind.INPUT)
data_space = SolutionSpace({"thickness": {"t": H1}}, kind=SolutionKind.DATA)

# Create the corresponding test spaces
test_disp = disp_space.create_test_space()
test_therm = therm_space.create_test_space()

# Set up the full set of spaces
spaces = {
    "disp": disp_space,
    "therm": therm_space,
    "test_disp": test_disp,
    "test_therm": test_therm,
    "data": data_space,
}

# Create the thermal problem
mesh = Mesh("plate.inp")
problem = Problem("thermal_module", mesh, geo_space, spaces)

problem.add_integrand(
    "thermal",
    domains=["SURFACE1"],
    integrand=weak_thermal,
    space_names=["therm", "test_therm"],
)
problem.add_integrand(
    "plane_stress",
    domains=["SURFACE1"],
    integrand=weak_plane_stress,
    space_names=["therm", "disp", "test_disp", "data"],
)

# Apply the boundary conditions
lines = ["LINE4"]
problem.add_boundary_condition(
    "dirichlet", ["u", "v"], lines, space_names=["disp", "test_disp"]
)
lines = ["LINE1", "LINE2", "LINE3", "LINE4"]
problem.add_boundary_condition(
    "dirichlet", ["temp"], lines, space_names=["therm", "test_therm"]
)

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

# Plot the solution
grid = build_grid(problem, "u", x)
grid.plot(scalars="u", cmap="coolwarm", show_edges=True)
