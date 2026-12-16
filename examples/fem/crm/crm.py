import argparse
import os

# Import Flume framework linkages
from flume.interfaces.pyoptsparse_interface import FlumePyOptSparseInterface
from flume.interfaces.paropt_interface import FlumeParOptInterface
from flume.base_classes.state import State
from flume.base_classes.analysis import Analysis
from flume.base_classes.system import System
from flume.base_classes.amigo import AmigoStatic, AmigoOutput
from flume.utils.ks_aggregation import KSAggregation

from crm_utils import build_crm_model, write_cell_output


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

    options = {
        "Print file": os.path.join(prefix, "SNOPT_print.out"),
        "Summary file": os.path.join(prefix, "SNOPT_summary.out"),
        "Major optimality tolerance": 1e-4,
        "Major feasibility tolerance": 1e-6,
    }

    global_var_vals = {}
    for name in design_var_names:
        flume_name = f"src.{name}"
        global_var_vals[flume_name] = t_init

    # Perform the optimization
    result = interface.optimize_system(
        optimizer="SNOPT",
        x0dict=global_var_vals,
        opt_prob_name="CRM",
        options=options,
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

    write_cell_output(
        crm_problem,
        "stress",
        outputs["output.stress"],
        domains,
        os.path.join(prefix, "stress.vtu"),
    )

    # Overwrite the stresses with the thicknesses
    for i, name in enumerate(design_var_names):
        stress_name = f"ElementFieldOutputstressQUADRILATERAL{i}.stress0"
        outputs[stress_name] = crm_flume.variables[name].value

    write_cell_output(
        crm_problem,
        "thickness",
        outputs["output.stress"],
        domains,
        os.path.join(prefix, "thickness.vtu"),
    )
