import argparse
import amigo as am
from amigo.fem.elements import MITCPlate
from amigo.fem import Mesh, Problem, CellType, Formulation, build_grid
from amigo.fem import Space, FunctionSpace, SolutionSpace, Conformity

# Minimize mass subject to a stress constraint
# Objective is proportional to t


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


def traction(test, soln, data=None, geo=None):
    w = test["w"].value
    fz = 1e3
    return -fz * w


def constitutive(soln, data=None, geo=None):
    t = soln["t"]

    E = 70e9
    nu = 0.3
    ks = 5.0 / 6.0

    G = 0.5 * E / (1.0 + nu)
    D = E / (1.0 - nu**2)

    D11 = D * t**3 / 12.0
    D12 = nu * D11
    D22 = D11
    D66 = 0.5 * D11 * (1 - nu)

    As44 = ks * G * t
    As55 = As44

    return (D11, D12, D22, D66), (As44, As55)


parser = argparse.ArgumentParser()
parser.add_argument(
    "--build", dest="build", action="store_true", default=False, help="Enable building"
)
parser.add_argument(
    "--solver",
    dest="solver",
    choices=["cholesky", "cholesky_left", "ldl", "scipy", "cuda"],
    default="cholesky",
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

surfaces = ["SURFACE1"]
integrand_map = {"plate": {"target": surfaces}, "traction": {"target": surfaces}}

bc_map = {
    "clamped": {
        "type": "dirichlet",
        "input": ["w", "rx", "ry"],
        "target": ["LINE1", "LINE2", "LINE3", "LINE4"],
    },
}
# Load the plate
mesh = Mesh("plate.inp")

ctype = CellType.QUADRILATERAL
mitc_plate = MITCPlate()

# Set up spaces
H1 = FunctionSpace(func_space=Space.H1, degree=1, conformity=Conformity.GLOBAL)
soln_space = SolutionSpace({"soln": {("w", "rx", "ry"): H1}})


# Initialize the plate problem
module_name = "plate"
form = Formulation.WEAK
problem = Problem(
    module_name, mesh, soln_space, geo_space, data_space, formulation=form
)

# Add the strain energy contribution
surfaces = ["SURFACE1"]
elem_objs = {
    ctype: mitc_plate.create_element(name="Plate", ctype=ctype, formulation=form)
}
problem.add_integrand("plate", surfaces, elem_objs=elem_objs)

# Add the traction
elem_objs = {
    ctype: mitc_plate.create_element(
        name="Traction", ctype=ctype, integrand=traction, formulation=form
    )
}
problem.add_integrand("traction", surfaces, elem_objs=elem_objs)

# Apply the boundary conditions
names = ["w", "rx", "ry"]
lines = ["LINE1", "LINE2", "LINE3", "LINE4"]
problem.add_boundary_condition("dirichlet", names, lines)

# Create the finite element problem
model = problem.create_model()

if args.build:
    model.build_module()

model.initialize()

print("Number of variables... ", model.num_variables)
print("Number of constraints... ", model.num_constraints)


x = model.create_vector()
g = model.create_vector()
mat = model.create_matrix()

model.eval_gradient(x, g)
model.eval_hessian(x, mat)

ldl = am.SparseLDL(mat, am.SolverType.LDL, ustab=0.001)
flag = ldl.factor()

x[:] = -g[:]
ldl.solve(x.get_vector())

print("Plotting...")
grid = build_grid(problem, "w", x)
grid.plot(scalars="w", cmap="coolwarm", show_edges=True)
