import amigo as am
from amigo.fem import (
    Mesh,
    Problem,
    SolutionSpace,
    FunctionSpace,
    Space,
    SolutionKind,
    build_grid,
)
import argparse


def generate_mesh(filename="mesh.inp"):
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
    Ly = 3.0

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

    gmsh.write(filename)
    gmsh.finalize()


def potential(geo, soln=None):
    u = soln["u"].vec
    div = soln["u"].div
    alpha = 0.05

    x = geo["x"].value
    y = geo["y"].value

    f = 1.0 - x**2 - y**2
    return 0.5 * (alpha * (u[0] ** 2 + u[1] ** 2) + div**2 - 2 * f * div)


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

H1 = FunctionSpace(func_space=Space.H1, degree=1)
Hdiv = FunctionSpace(func_space=Space.HDIV, degree=1)

geo_space = SolutionSpace({"coordinates": {("x", "y"): H1}}, kind=SolutionKind.DATA)
soln_space = SolutionSpace({"vector": {"u": Hdiv}}, kind=SolutionKind.INPUT)
spaces = {"soln": soln_space}

mesh = Mesh("mesh.inp")
problem = Problem("hdiv_module", mesh, geo_space, spaces)
problem.add_integrand("plane_stress", ["SURFACE1"], potential)

lines = ["LINE1", "LINE2", "LINE3", "LINE4"]
problem.add_boundary_condition("dirichlet", ["u"], lines)

model = problem.create_model()
if args.build:
    model.build_module()

model.initialize()

# Create the vectors and matrices for the model
x = model.create_vector()
g = model.create_vector()
mat = model.create_matrix()

print("Evaluating the Hessian...")
model.eval_gradient(x, g)
model.eval_hessian(x, mat)

# Solve the equations
print("Solving...")
chol = am.SparseLDL(mat, ustab=0.1, solver_type=am.SolverType.LDL)
flag = chol.factor()

# Solve the equations
x[:] = -g[:]
chol.solve(x.get_vector())
