import numpy as np
from amigo.fem import Problem, Mesh, basis, build_grid
import amigo as am
import argparse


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


def potential(soln, data=None, geo=None):
    u = soln["u"].value
    ux, uy = soln["u"].grad

    x = geo["x"].value
    y = geo["y"].value
    f = -2 * np.pi**2 * am.sin(np.pi * (x + 0.5)) * am.sin(np.pi * (y + 0.5))

    wf = 0.5 * (ux * ux + uy * uy) - f * u
    return wf


# Set arguments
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

# Initialize the spaces (same for all domains)
soln_space = basis.SolutionSpace({"soln": {"u": "H1"}})
geo_space = basis.SolutionSpace({"geo": {("x", "y"): "H1"}})
data_space = None

# Create the problem class
mesh = Mesh("plate.inp")
problem = Problem("poisson", mesh, soln_space, geo_space, data_space)

problem.add_integrand("poisson", ["SURFACE1"], potential)

lines = ["LINE1", "LINE2", "LINE3", "LINE4"]
problem.add_boundary_condition("dirichlet", ["u"], lines)

# Create the finite-element module
model = problem.create_model()

# Build the model
if args.build:
    model.build_module()

model.initialize()

mat = model.create_matrix()
x = model.create_vector()
g = model.create_vector()

model.eval_hessian(x, mat)
model.eval_gradient(x, g)

ldl = am.SparseLDL(mat, am.SolverType.CHOLESKY)
ldl.factor()

x[:] = -g[:]
ldl.solve(x.get_vector())

# Plot the solution field
grid = build_grid(problem, "u", x)
grid.plot(scalars="u", cmap="coolwarm", show_edges=True)
