import argparse
import amigo as am
import numpy as np
from amigo.fem import (
    SolutionSpace,
    Mesh,
    Problem,
    Formulation,
    FunctionSpace,
    Space,
    SolutionKind,
)
from amigo.fem.visualization import build_grid


def generate_mesh():
    import gmsh

    gmsh.initialize()
    gmsh.model.add("plate")
    lc = 0.01
    L = 1.0  # length of a segment

    # Geometry points rectangle
    gmsh.model.geo.addPoint(0, 0, 0, lc, 1)
    gmsh.model.geo.addPoint(L, 0, 0, lc, 2)
    gmsh.model.geo.addPoint(L, L, 0, lc, 3)
    gmsh.model.geo.addPoint(0, L, 0, lc, 4)

    gmsh.model.geo.addLine(1, 2, 1)
    gmsh.model.geo.addLine(2, 3, 2)
    gmsh.model.geo.addLine(3, 4, 3)
    gmsh.model.geo.addLine(4, 1, 4)

    gmsh.model.geo.addCurveLoop([1, 2, 3, 4], 1)
    gmsh.model.geo.addPlaneSurface([1], 1)
    gmsh.model.geo.synchronize()
    gmsh.model.mesh.generate(2)
    gmsh.write("plate.inp")

    gmsh.finalize()


def integrand(geo, soln=None, test=None):
    v = test["u"].value
    vx = test["u"].grad

    ux = soln["u"].grad

    x = geo["x"].value
    y = geo["y"].value
    f = -2 * np.pi**2 * am.sin(np.pi * (x + 0.5)) * am.sin(np.pi * (y + 0.5))

    return vx[0] * ux[0] + vx[1] * ux[1] - v * f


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

# Create finite-element space
H1 = FunctionSpace(func_space=Space.H1, degree=1)

# Create the solution spaces
geo_space = SolutionSpace({"coordinates": {("x", "y"): H1}}, kind=SolutionKind.DATA)
soln_space = SolutionSpace({"displacement": {"u": H1}}, kind=SolutionKind.INPUT)

# Add the test and solution spaces
spaces = {"soln": soln_space, "test": soln_space.create_test_space()}

# Load the plate
mesh = Mesh("plate.inp")
problem = Problem("poisson", mesh, geo_space, spaces, formulation=Formulation.WEAK)

problem.add_integrand("poisson", ["SURFACE1"], integrand)

lines = ["LINE1", "LINE2", "LINE3", "LINE4"]
problem.add_boundary_condition("dirichlet", ["u"], lines)

model = problem.create_model()

if args.build:
    model.build_module()

model.initialize()

x = model.create_vector()
g = model.create_vector()
mat = model.create_matrix()

model.eval_gradient(x, g)
model.eval_hessian(x, mat)

ldl = am.SparseLDL(mat, am.SolverType.LDL)
ldl.factor()

x[:] = -g[:]
ldl.solve(x.get_vector())

# u = x["soln.u"]
# u_exact = np.sin(np.pi * (xpts + 0.5)) * np.sin(np.pi * (ypts + 0.5))

# Plot the solution field
grid = build_grid(problem, "u", x)
grid.plot(scalars="u", cmap="coolwarm", show_edges=True)
