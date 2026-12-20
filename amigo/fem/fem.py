import amigo as am
import numpy as np
from .mesh import Mesh
from .element import FiniteElement, FiniteElementOutput, FiniteElementFieldOutput
from .fem_space import Space, SolutionSpace, Formulation, SolutionKind
from .basis import make_basis
from .dof_handler import DofSource, DegreesOfFreedom
from .boundary_conditions import BoundaryConditions
from .quadrature import make_quadrature, ReducedQuadQuadrature


class _UnsetArgType:
    pass


_UNSETARG = _UnsetArgType()


class Problem:
    def __init__(
        self,
        module_name: str,
        mesh: Mesh,
        geo_space: SolutionSpace,
        spaces: list[SolutionSpace],
        formulation: Formulation = Formulation.POTENTIAL,
    ):
        self.mesh = mesh
        self.geo_space = geo_space
        self.spaces = spaces
        self.formulation = formulation

        # Create the degrees of freedom for the geometry space
        self.geo_dof = DegreesOfFreedom(self.mesh, self.geo_space)

        # Create the dofs for the remaining spaces
        self.dofs = {
            name: DegreesOfFreedom(self.mesh, space)
            for name, space in self.spaces.items()
        }

        # Initialize the model
        self._model = am.Model(module_name)

        # Add the degrees of freedom to the model
        self.geo_dof.add_source(self._model)
        for name in self.dofs:
            self.dofs[name].add_source(self._model)

        # Extract any dirichlet boundary conditions direct from the DofHandler.
        # These are set in the input file
        for name in self.dofs:
            dof_handler = self.dofs[name].get_dof_handler()
            bcs = dof_handler.get_dirichlet_bcs()
            if len(bcs) > 0:
                for bc_name in bcs:
                    comp_name = self.spaces[name].get_component_name(bc_name)
                    if comp_name is not None:
                        self._model.add_fixed(
                            f"{comp_name}.{bc_name}", bcs[bc_name].dofs
                        )
                    else:
                        # Try to see if this is an alias
                        cannonical = self.spaces[name].resolve_names(bc_name)
                        comp_name = self.spaces[name].get_component_name(cannonical)
                        if comp_name is not None:
                            self._model.add_fixed(
                                f"{comp_name}.{cannonical}", bcs[bc_name].dofs
                            )

        return

    def _get_spaces(self, space_names: str | list[str] | None):
        # Use only the selected spaces
        if space_names is None:
            spaces = self.spaces
        else:
            if isinstance(space_names, str):
                space_names = [space_names]

            for comp_name in space_names:
                if comp_name not in self.spaces.keys():
                    raise ValueError(f"Space {comp_name} not found")

            spaces = {name_: self.spaces[name_] for name_ in space_names}
        return spaces

    def _process_input_objs(self, elem_objs):
        # Add the element objects to an internal object so as not to
        # modify the default argument
        element_objs = {}
        for elem_name, obj in elem_objs.items():
            element_objs[elem_name] = obj

        return element_objs

    def _create_element_objs(self, name, spaces, domains, integrand, elem_objs={}):
        # Figure out the cell types that we need
        ctypes = self.mesh.get_cell_types(domains)

        # Loop over the element types for this integrand
        for ctype in ctypes:
            if ctype in elem_objs:
                continue

            if integrand is None:
                raise ValueError(f"integrand not specified for {ctype.name}")

            # Set the element name
            elem_name = f"Element{name}{ctype.name}"

            # Get the geometry basis object
            geo_basis = make_basis(self.geo_space, ctype)

            # Create the basis list for each space
            basis = {name_: make_basis(spaces[name_], ctype) for name_ in spaces}

            # Get the quadrature rule
            quadrature = make_quadrature(spaces, ctype)

            # Create the element object
            obj = FiniteElement(elem_name, geo_basis, basis, quadrature, integrand)

            # Set this into the element dictionary
            elem_objs[ctype] = obj

        return elem_objs

    def add_integrand(
        self,
        name: str,
        domains: list[str] | None = None,
        integrand=None,
        elem_objs: dict = {},
        space_names: str | list[str] | None = None,
    ):
        spaces = self._get_spaces(space_names)
        elem_objs = self._process_input_objs(elem_objs)

        # Build the element objects, if needed
        self._create_element_objs(name, spaces, domains, integrand, elem_objs)

        for block_id in self.mesh.get_block_ids(domains):
            ctype = self.mesh.get_cell_type(block_id)
            elem = elem_objs[ctype]
            comp_name = f"Element{name}{ctype.name}{block_id}"

            # Add the element/component
            nelems = self.mesh.get_num_elements(block_id)
            self._model.add_component(comp_name, nelems, elem)

            # Link the geometry and general dofs
            self.geo_dof.link_dof(self._model, block_id, comp_name)
            for space_name in spaces:
                self.dofs[space_name].link_dof(self._model, block_id, comp_name)

                dof_handler = self.dofs[space_name].get_dof_handler()
                soln_space = spaces[space_name]

                # Loop through and check if signs need to be set on any of the spaces
                for space in soln_space.get_spaces():
                    if space.func_space == Space.HDIV:
                        signs = dof_handler.get_dof_signs(space, block_id)
                        self._model.set_data(f"{comp_name}.hdiv_signs", signs)
                    elif space.func_space == Space.HCURL:
                        signs = dof_handler.get_dof_signs(space, block_id)
                        self._model.set_data(f"{comp_name}.hcurl_signs", signs)

    def add_boundary_condition(
        self,
        bc_type: str,
        field_names: str | list[str],
        domains: str | list[str] | None,
        space_names: str | list[str] | None = None,
        callback=None,
        scale=None,
        bc_name=None,
    ):
        spaces = self._get_spaces(space_names)

        for comp_name in spaces:
            dof_handler = self.dofs[comp_name].get_dof_handler()

            # Build the boundary condition object
            bcs = BoundaryConditions(
                bc_type=bc_type,
                field_names=field_names,
                domains=domains,
                callback=callback,
                scale=scale,
                dof_handler=dof_handler,
                formulation=self.formulation,
            )

            bcs.add_bcs(self._model, bc_name)

        return

    def _create_output_objs(
        self, name, spaces, domains, output_names, output_func, output_objs
    ):
        # Figure out the cell types that we need
        ctypes = self.mesh.get_cell_types(domains)

        # Loop over the element types for generating the output function
        for ctype in ctypes:
            if ctype in output_objs:
                continue

            elem_name = f"ElementOutput{name}{ctype.name}"

            # Make the geometry and solution basis classes
            geo_basis = make_basis(self.geo_space, ctype)
            basis = {name_: make_basis(spaces[name_], ctype) for name_ in spaces}

            # Create the quadrature instance
            quadrature = make_quadrature(spaces, ctype)

            # Create the output object
            obj = FiniteElementOutput(
                elem_name, geo_basis, basis, quadrature, output_names, output_func
            )

            # Set this into the output dictionary
            output_objs[ctype] = obj

        return

    def add_integrated_output(
        self,
        name: str = "outputs",
        domains: str | list[str] | None = None,
        output_names: list[str] = [],
        output_func=None,
        output_objs: dict = {},
        space_names: str | list[str] | None = None,
    ):
        """
        Add integrated functional outputs to the model and link them.
        """
        spaces = self._get_spaces(space_names)
        output_objs = self._process_input_objs(output_objs)

        self._create_output_objs(
            name, spaces, domains, output_names, output_func, output_objs
        )

        # Add the outputs component
        self._model.add_component(name, 1, DofSource(output_names=output_names))

        for block_id in self.mesh.get_block_ids(domains):
            ctype = self.mesh.get_cell_type(block_id)
            obj = output_objs[ctype]
            comp_name = f"ElementOutput{name}{ctype.name}{block_id}"

            # Add the element/component
            nelems = self.mesh.get_num_elements(block_id)
            self._model.add_component(comp_name, nelems, obj)

            # Link all the element dof to the component
            self.geo_dof.link_dof(self._model, block_id, comp_name)
            for space_name in spaces:
                self.dofs[space_name].link_dof(self._model, block_id, comp_name)

            # Link the outputs
            for out_name in output_names:
                self._model.link(f"{comp_name}.{out_name}", f"{name}.{out_name}[0]")

        return

    def _create_field_output_objs(
        self,
        name,
        spaces,
        domains,
        output_space: SolutionSpace,
        output_func,
        output_objs: dict = {},
    ):
        # Figure out the cell types that we need
        ctypes = self.mesh.get_cell_types(domains)

        # Loop over the element types for generating the output function
        for ctype in ctypes:
            if ctype in output_objs:
                continue

            if output_func is None:
                raise ValueError(f"output_func not specified for {ctype.name}")

            elem_name = f"ElementFieldOutput{name}{ctype.name}"

            # Get the basis objects for the element type
            # Make the geometry and solution basis classes
            geo_basis = make_basis(self.geo_space, ctype)
            basis = {name_: make_basis(spaces[name_], ctype) for name_ in spaces}
            output_basis = make_basis(output_space, ctype)

            # Create the output object
            obj = FiniteElementFieldOutput(
                elem_name, geo_basis, basis, output_basis, output_func
            )

            # Set this into the output dictionary
            output_objs[ctype] = obj

        return

    def add_field_output(
        self,
        name: str,
        output_space: SolutionSpace,
        domains: None | str | list[str] | _UnsetArgType = None,
        output_func=None,
        output_objs: dict = {},
        space_names: str | list[str] | None = None,
    ):
        if (
            output_space.kind != SolutionKind.OUTPUT
            or output_space.kind != SolutionKind.CONSTRAINT
        ):
            raise ValueError("Output space must be kind = OUTPUT or CONSTRAINT")

        spaces = self._get_spaces(space_names)
        output_objs = self._process_input_objs(output_objs)

        # Create the output dof
        output_dof = DegreesOfFreedom(self.mesh, output_space)
        output_dof.add_source(self._model)

        # Figure out which elements need to be created
        if domains is _UNSETARG:
            domains = output_space.get_domains()
        self._create_field_output_objs(
            name, spaces, domains, output_space, output_func, output_objs
        )

        # Add the element component objects
        for block_id in self.mesh.get_block_ids(domains):
            ctype = self.mesh.get_cell_type(block_id)
            elem = output_objs[ctype]
            comp_name = f"ElementFieldOutput{name}{ctype.name}{block_id}"

            # Add the element/component
            nelems = self.mesh.get_num_elements(block_id)
            self._model.add_component(comp_name, nelems, elem)

            # Link the geometry and general dofs
            self.geo_dof.link_dof(self._model, block_id, comp_name)
            for space_name in spaces:
                self.dofs[space_name].link_dof(self._model, block_id, comp_name)

            # Link the output dof
            output_dof.link_dof(self._model, block_id, comp_name)

        return

    def create_model(self):
        """Create and return the Amigo model"""

        # Set the node locations directly
        spatial_dim = self.mesh.get_spatial_dim()
        spatial_names = ["x", "y", "z"][:spatial_dim]

        # Get the first (and what should be the only) function space
        geo_name = self.geo_space.get_component_names()[0]
        names, _ = self.geo_space.get_fields_and_space(geo_name)
        coords = self.geo_dof.get_coordinates()
        for k, name in enumerate(names):
            if name in spatial_names:
                self._model.set_data(f"{geo_name}.{name}", coords[:, k])

        model = self._model
        self._model = None

        return model
