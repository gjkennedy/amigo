import amigo as am
import numpy as np
from .dof_handler import DofHandler
from .fem_space import Formulation


class ScaledBC(am.Component):
    def __init__(self, name, input_name=[], scale=[1.0, 1.0]):
        super().__init__(name)

        if len(scale) != 2:
            raise ValueError("scale must be of length 2")

        self.input_name = input_name

        self.add_constant(f"scale_left", value=scale[0])
        self.add_constant(f"scale_right", value=scale[1])

        for name in self.input_name:
            self.add_input(f"{name}_left", value=1.0)
            self.add_input(f"{name}_right", value=1.0)
            self.add_constraint(f"res_{name}")

        return

    def compute(self):
        scale_left = self.constants["scale_left"]
        scale_right = self.constants["scale_right"]

        for name in self.input_name:
            self.constraints[f"res_{name}"] = (
                scale_left * self.inputs[f"{name}_left"]
                + scale_right * self.inputs[f"{name}_right"]
            )
        return


class CustomOrderedBCs:
    def __init__(self, dir=1, start=True, end=True):
        self.dir = dir
        self.start = start
        self.end = end

    def __call__(self, name, targets, dof_handler):
        mesh = dof_handler.get_mesh()
        mapping = dof_handler.get_dof_to_node_map(name)
        inverse = np.empty_like(mapping)
        inverse[mapping] = np.arange(len(mapping))

        # Get the targets
        a, b = targets
        id_a = mesh.get_block_ids(a)
        id_b = mesh.get_block_ids(b)

        coord_left, nodes_left = self._get_ordered_dof(
            id_a, mesh, inverse, self.start, self.end
        )
        coord_right, nodes_right = self._get_ordered_dof(
            id_b, mesh, inverse, self.start, self.end
        )

        if len(nodes_left) != len(nodes_right):
            raise Exception(f"nnodes left != nnodes right")

        # Reorder the nodes to match
        return self._reorder_nodes(coord_left, nodes_left, coord_right, nodes_right)

    def _get_ordered_dof(
        self, ids, mesh, imapping, start: bool = True, end: bool = True
    ):
        # Get the node numbers from the mesh
        all_nodes = []
        for id in ids:
            all_nodes.extend(mesh.blocks[id].connectivity.flatten())
        unique_nodes = list(dict.fromkeys(all_nodes))

        if not start or not end:
            if not start:
                unique_nodes = unique_nodes[1:]
            if not end:
                unique_nodes = unique_nodes[:-1]

        y = mesh.X[unique_nodes, self.dir]

        return y, imapping[unique_nodes]

    def _reorder_nodes(self, coord_left, nodes_left, coord_right, nodes_right):
        nodes_left = np.array(nodes_left)
        nodes_right = np.array(nodes_right)

        idx_left = np.argsort(coord_left)
        idx_right = np.argsort(coord_right)

        return nodes_left[idx_left], nodes_right[idx_right]


class BoundaryConditions:
    def __init__(
        self,
        bc_type: str,
        input_names: list[str],
        domains: str | list[str],
        dof_handler: DofHandler,
        formulation: Formulation = Formulation.POTENTIAL,
        callback=None,
        scale=None,
    ):
        # Check if the name of the boundary conditions is recognized
        self.bc_type = bc_type
        self.input_names = input_names
        if isinstance(domains, str):
            self.domains = [domains]
        else:
            self.domains = domains
        self.callback = callback
        self.scale = scale
        self.dof_handler = dof_handler
        self.formulation = formulation

        if not (
            bc_type == "dirichlet" or bc_type == "continuity" or bc_type == "scaled"
        ):
            raise ValueError(f"Unrecognized boundary condition type {bc_type}")

        if (bc_type == "continuity" or bc_type == "scaled") and self.callback == None:
            raise ValueError("callback not defined for continuity or scaled BCs")
        if bc_type == "scaled" and self.scale == None:
            raise ValueError("scale not defined for continuity BCs")

        return

    def _get_target_dof(self, name: str, domains: list[str]):
        all_dof = []
        for domain in domains:
            dof = self.dof_handler.get_dof_in_domain(name, domain)
            all_dof.extend(dof)

        return np.unique(all_dof)

    def add_bcs(self, model, bc_name=None):
        """Add the boundary conditions to the model"""

        # Get the solution space
        solution_space = self.dof_handler.get_solution_space()

        if self.bc_type == "dirichlet":
            # Add boundary conditions from the input specification
            for name in self.input_names:
                comp_name = solution_space.get_component_name(name)
                if comp_name is not None:
                    dof = self._get_target_dof(name, self.domains)
                    model.add_fixed(f"{comp_name}.{name}", dof)
                else:
                    resolved = solution_space.resolve_names(name)
                    if resolved is not None:
                        comp_name = solution_space.get_component_name(resolved)
                        dof = self._get_target_dof(resolved, self.domains)
                        model.add_fixed(f"{comp_name}.{resolved}", dof)
        else:
            for name in self.input_names:
                comp_name = solution_space.get_component_name(name)
                left_dofs, right_dofs = self.callback(
                    name, self.domains, self.dof_handler
                )

                if self.bc_type == "continuity":
                    model.link(
                        f"{comp_name}.{name}",
                        f"{comp_name}.{name}",
                        src_indices=left_dofs,
                        tgt_indices=right_dofs,
                    )

                elif self.bc_type == "scaled":
                    class_name = f"ScaledBC"
                    bc_src = ScaledBC(class_name, self.input_names, scale=self.scale)

                    if len(left_dofs) > 0:
                        model.add_component(f"{bc_name}", len(left_dofs), bc_src)

                        model.link(
                            f"{comp_name}.{name}",
                            f"{bc_name}.{name}_left",
                            src_indices=left_dofs,
                        )
                        model.link(
                            f"{comp_name}.{name}",
                            f"{bc_name}.{name}_right",
                            src_indices=right_dofs,
                        )
        return
