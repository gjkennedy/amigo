import argparse
import numpy as np
import amigo as am
from amigo.fem import (
    Mesh,
    Problem,
    CellType,
    SolutionSpace,
    FunctionSpace,
    Space,
    Conformity,
)
from amigo.fem.elements import MITCShell
from amigo.fem.visualization import build_grid, build_cell_grid

# Import Flume framework linkages
from flume.interfaces.pyoptsparse_interface import FlumePyOptSparseInterface
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.state import State
from flume.base_classes.analysis import Analysis
from flume.base_classes.system import System
from flume.base_classes.amigo import AmigoStatic, AmigoOutput
from flume.utils.ks_aggregation import KSAggregation


class PassThrough(Analysis):
    def __init__(
        self,
        obj_name: str,
        sub_analyses: list = [],
        var_names: str | list[str] = [],
        **kwargs,
    ):
        # Perform the base class object initialization
        self.default_parameters = {}
        super().__init__(obj_name=obj_name, sub_analyses=sub_analyses, **kwargs)

        self.var_names = var_names
        self.variables = {}

        for name in self.var_names:
            state = State(value=1.0, desc="A variable", source=self)
            self.variables[name] = state

        return

    def _analyze(self):
        self.outputs = {}
        for name in self.var_names:
            value = self.variables[name].value
            output = State(value=value, desc="Another variable", source=self)
            self.outputs[name] = output

        return

    def _analyze_adjoint(self):
        for name in self.var_names:
            self.variables[name].deriv += self.outputs[name].deriv

        return


def traction(soln, geo=None, data=None):
    w = soln["w"].value
    fz = 10e3  # 1 kN / m^2

    return -w * fz


class IsoConstitutive:
    def __init__(
        self,
        thickness_scale=0.01,
        E=70e9,
        nu=0.3,
        ks=0.8333,
        penalty=1e-4,
        rho=2700.0,
        allow=120e6,
    ):

        self.thickness_scale = thickness_scale
        self.E = E
        self.nu = nu
        self.ks = ks
        self.penalty = penalty
        self.rho = rho
        self.allow = allow

    def constitutive(self, soln, data=None, geo=None):
        # Evaluate the constitutive properties based on the thickness
        t = self.thickness_scale * data["t"].value

        G = 0.5 * self.E / (1.0 + self.nu)
        D = self.E / (1.0 - self.nu**2)

        A11 = D * t
        A12 = self.nu * A11
        A22 = A11
        A66 = 0.5 * A11 * (1 - self.nu)

        D11 = D * t**3 / 12.0
        D12 = self.nu * D11
        D22 = D11
        D66 = 0.5 * D11 * (1 - self.nu)

        As44 = self.ks * G * t
        As55 = As44

        # Drill penalty
        kdrill = t * self.E * self.penalty

        return (A11, A12, A22, A66), (D11, D12, D22, D66), (As44, As55), kdrill

    def compute_vm(self, h, ex0, ey0, gxy0, kx, ky, kxy):
        D = self.E / (1.0 - self.nu**2)

        exx = ex0 + h * kx
        eyy = ey0 + h * ky
        gxy = gxy0 + h * kxy

        sxx = D * (exx + self.nu * eyy)
        syy = D * (eyy + self.nu * exx)
        sxy = 0.5 * (1.0 - self.nu) * D * gxy

        eps = 1e-4
        vm = am.sqrt(eps + 0.5 * ((sxx - syy) ** 2 + sxx**2 + syy**2) + 3 * sxy**2)

        return vm

    def von_mises(self, soln, data=None, geo=None):
        t = self.thickness_scale * data["t"].value

        # Planar strains
        ex0 = soln["ex"].value
        ey0 = soln["ey"].value
        gxy0 = soln["gxy"].value

        # Gradients for the bending terms
        u1x, u1y = soln["u1"].grad
        v1x, v1y = soln["v1"].grad
        kx = u1x
        ky = v1y
        kxy = u1y + v1x

        vm_t = self.compute_vm(0.5 * t, ex0, ey0, gxy0, kx, ky, kxy)
        vm_b = self.compute_vm(-0.5 * t, ex0, ey0, gxy0, kx, ky, kxy)

        stress = am.max2(vm_t, vm_b) / self.allow

        return {"stress": stress}

    def pointwise_mass(self, soln, data=None, geo=None):
        t = self.thickness_scale * data["t"].value
        return {"mass": self.rho * t}


def build_crm_model(filename="CRM_box_2nd.bdf", build=False):
    # Load the mesh
    mesh = Mesh(filename)
    domains = mesh.get_domain_names()

    constitutive_obj = IsoConstitutive()

    # Create the shell element
    ctype = CellType.QUADRILATERAL
    mitc_shell = MITCShell(constitutive=constitutive_obj.constitutive)
    soln_space, geo_space, data_space, output_space = mitc_shell.get_default_spaces()

    # Set up the data space so that it's constant over each component
    const = FunctionSpace(func_space=Space.CONST, conformity=Conformity.COMPONENT)
    data_space = SolutionSpace({"data": {"t": const}})

    # Compute the output
    module_name = "crm_module"
    problem = Problem(module_name, mesh, soln_space, geo_space, data_space)

    # Add the shell element
    elem_objs = {
        ctype: mitc_shell.create_element(
            name="Shell", ctype=ctype, soln_space=soln_space, data_space=data_space
        )
    }
    problem.add_integrand("shell", domains, elem_objs=elem_objs)

    # Add the shell traction
    elem_objs = {
        ctype: mitc_shell.create_element(
            name="Traction",
            ctype=ctype,
            soln_space=soln_space,
            data_space=data_space,
            integrand=traction,
        )
    }
    problem.add_integrand("traction", domains, elem_objs=elem_objs)

    # Add a field output
    L2 = FunctionSpace(func_space=Space.L2, degree=0)
    output_space = SolutionSpace({"output": {"stress": L2}}, domains=domains)
    output_objs = {
        ctype: mitc_shell.create_element_field_output(
            "stress",
            ctype,
            soln_space=soln_space,
            data_space=data_space,
            output_space=output_space,
            output_function=constitutive_obj.von_mises,
        )
    }

    problem.add_field_output(
        "stress", output_space, domains=domains, output_objs=output_objs
    )

    # Add an integrated output
    output_objs = {
        ctype: mitc_shell.create_element_output(
            name="Mass",
            ctype=ctype,
            output_names=["mass"],
            output_function=constitutive_obj.pointwise_mass,
            data_space=data_space,
        )
    }

    names = ["mass"]
    problem.add_integrated_output(
        "mass", domains=domains, output_names=names, output_objs=output_objs
    )

    # Add the shell normals
    MITCShell.add_shell_normals(problem, domains)

    # Create the model
    model = problem.create_model()

    # Add the shell normals to the output
    if build:
        model.build_module()

    model.initialize()

    # Set the shell normals
    MITCShell.set_shell_normals(model)

    design_var_names = []
    for domain in domains:
        design_var_names.append(f"data.t.{domain}")

    return problem, model, domains, design_var_names


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--build", action="store_true", default=False)
    parser.add_argument(
        "--solver",
        dest="solver",
        choices=["cholesky", "cholesky_left", "ldl", "scipy", "cuda"],
        default="cholesky",
    )
    args = parser.parse_args()

    prefix = "./results/"

    crm_problem, crm_model, domains, design_var_names = build_crm_model(
        build=args.build
    )

    names = ["u", "v", "w", "rx", "ry", "rz"]
    soln_names = []
    output_names = {}
    for name in names:
        soln_names.append(f"soln.{name}")
        output_names[f"soln.{name}"] = f"soln.{name}"

    src_flume = PassThrough("src", var_names=design_var_names)

    # Construct the Flume node that computes the displacement solution field
    crm_flume = AmigoStatic(
        crm_model,
        "wing",
        data_names=design_var_names,
        output_names=output_names,
        sub_analyses=[src_flume],
    )

    # Construct the Flume node that outputs the volume
    stress_flume = AmigoOutput(
        crm_model,
        "stress",
        data_names=design_var_names,
        input_names=soln_names,
        output_names=["output.stress"],
        sub_analyses=[crm_flume, src_flume],
    )

    # Construct the object that approximates the max elemental stress with KS aggregation
    aggregation = KSAggregation(
        "aggregation",
        sub_analyses=[stress_flume],
        var_name="output.stress",
        rho_ks=50.0,
        ks_mode="max",
    )

    mass_flume = AmigoOutput(
        crm_model,
        "mass",
        data_names=design_var_names,
        input_names=[],
        output_names=["mass.mass[0]"],
        sub_analyses=[src_flume],
    )

    # Set the initial design variable values
    t_init = 5.0  # 5 mm
    for name in design_var_names:
        src_flume.set_var_values({name: t_init})

    # Construct the System for the stress minimization problem with a volume constraint
    system = System(
        "system", top_level_analysis_list=[mass_flume, aggregation], log_prefix=prefix
    )

    # Graph the networ,
    system.graph_network("crm_network", consolidated_graph=True)

    # Set the objective as the maximum stress
    objective_name = "mass.mass.mass[0]"
    system.declare_objective(global_obj_name=objective_name, obj_scale=1e-3)

    # Set the constraint on the volume
    ks_name = "aggregation.ks_approx"
    system.declare_constraints(
        global_con_name={ks_name: {"direction": "leq", "rhs": 1.0}}
    )

    # Declare the design variables
    t_lb = 2.5  # mm
    t_ub = 100.0  # 100 mm
    global_var_name = {}
    for name in design_var_names:
        flume_name = f"src.{name}"
        global_var_name[flume_name] = {"lb": t_lb, "ub": t_ub}

    system.declare_design_vars(global_var_name=global_var_name)

    # Construct the interface
    # interface = FlumeParOptInterface(
    #     flume_sys=system,  # update=continuation, callback=visualizer
    # )
    # options = interface.get_paropt_default_options(prefix)
    # options["algorithm"] = "mma"
    # options["mma_max_iterations"] = 75

    # Perform the optimization
    # result = interface.optimize_system(
    #     options=options, check_gradients=False, dh_fd=1e-8
    # )

    interface = FlumePyOptSparseInterface(flume_sys=system)

    global_var_vals = {}
    for name in design_var_names:
        flume_name = f"src.{name}"
        global_var_vals[flume_name] = t_init

    # Perform the optimization
    result = interface.optimize_system(
        optimizer="SNOPT",
        x0dict=global_var_vals,
        opt_prob_name="CRM",
    )

    x = crm_model.create_vector()
    data = crm_model.get_data_vector()

    # Set the design variables
    for name in design_var_names:
        data[name] = crm_flume.variables[name].value

    # Set the solution variables
    for name in soln_names:
        x[name] = crm_flume.outputs[name].value

    outputs = crm_model.create_output_vector()
    crm_model.compute_output(x, outputs)
    grid = build_cell_grid(
        crm_problem, "stress", outputs["output.stress"], domains=domains
    )
    grid.plot(scalars="stress", cmap="coolwarm", show_edges=True)
    grid.save("stress.vtu")


# # Set the structural thicknesses
# data = model.get_data_vector()

# x = model.create_vector()
# g = model.create_vector()
# mat = model.create_matrix()

# model.eval_gradient(x, g)
# model.eval_hessian(x, mat)

# ldl = am.SparseLDL(mat, am.SolverType.CHOLESKY, ustab=0.05)
# flag = ldl.factor()

# x[:] = -g[:]
# ldl.solve(x.get_vector())

# # Set the structural thicknesses
# data = model.get_data_vector()
# for i, domain in enumerate(domains):
#     tname = f"data.t.{domain}"
#     data[tname] = 1.0 + i

# outputs = model.create_output_vector()
# model.compute_output(x, outputs)
# grid = build_cell_grid(problem, "stress", outputs["output.stress"], domains=domains)
# grid.plot(scalars="stress", cmap="coolwarm", show_edges=True)
# grid.save("stress.vtu")
