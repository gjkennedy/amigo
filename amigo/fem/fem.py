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

        # TODO: Extract any dirichlet boundary conditions direct from the DofHandler.
        # These are set in the input file
        # handlers = [self.soln_dof.get_dof_handler()]
        # if self.test_dof is not None:
        #     handlers.append(self.test_dof.get_dof_handler())

        # for dof_handler in handlers:
        #     bcs = dof_handler.get_dirichlet_bcs()
        #     if len(bcs) > 0:
        #         for name in bcs:
        #             comp_name = self.soln_space.get_component_name(name)
        #             self._model.add_fixed(f"{comp_name}.{name}", bcs[name].dofs)

        return

    def _create_element_objs(self, name, domains, integrand, elem_objs={}):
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
            basis = {
                name: make_basis(space, ctype) for name, space in self.spaces.items()
            }

            # Get the quadrature rule
            quadrature = make_quadrature(self.spaces, ctype)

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
    ):
        # Build the element objects, if needed
        self._create_element_objs(name, domains, integrand, elem_objs)

        for block_id in self.mesh.get_block_ids(domains):
            ctype = self.mesh.get_cell_type(block_id)
            elem = elem_objs[ctype]
            comp_name = f"Element{name}{ctype.name}{block_id}"

            # Add the element/component
            nelems = self.mesh.get_num_elements(block_id)
            self._model.add_component(comp_name, nelems, elem)

            # Link the geometry and general dofs
            self.geo_dof.link_dof(self._model, block_id, comp_name)
            for name in self.dofs:
                self.dofs[name].link_dof(self._model, block_id, comp_name)

                dof_handler = self.dofs[name].get_dof_handler()
                soln_space = self.spaces[name]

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
        input_names: str | list[str],
        domains: str | list[str] | None,
        callback=None,
        scale=None,
        bc_name=None,
    ):
        for dof_name in self.dofs:
            dof_handler = self.dofs[dof_name].get_dof_handler()

            # Build the boundary condition object
            bcs = BoundaryConditions(
                bc_type=bc_type,
                input_names=input_names,
                domains=domains,
                callback=callback,
                scale=scale,
                dof_handler=dof_handler,
                formulation=self.formulation,
            )

            bcs.add_bcs(self._model, bc_name)

        return

    def _create_output_objs(
        self, name, domains, output_names, output_func, output_objs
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
            basis = {
                name: make_basis(space, ctype) for name, space in self.spaces.items()
            }

            # Create the quadrature instance
            quadrature = make_quadrature(self.spaces, ctype)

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
    ):
        """
        Add integrated functional outputs to the model and link them.
        """

        self._create_output_objs(name, domains, output_names, output_func, output_objs)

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
            for dof_name in self.dofs:
                self.dofs[dof_name].link_dof(self._model, block_id, comp_name)

            # Link the outputs
            for out_name in output_names:
                print(f"{comp_name}.{out_name}", f"{name}.{out_name}[0]")
                self._model.link(f"{comp_name}.{out_name}", f"{name}.{out_name}[0]")

        return

    def _create_field_output_objs(
        self,
        name,
        domains: str | list[str] | None,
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
            basis = {
                name: make_basis(space, ctype) for name, space in self.spaces.items()
            }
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
    ):
        if output_space.kind != SolutionKind.OUTPUT:
            raise ValueError("Output space must be kind = SolutionKind.OUTPUT")

        # Create the output dof
        output_dof = DegreesOfFreedom(self.mesh, output_space)
        output_dof.add_source(self._model)

        # Figure out which elements need to be created
        if domains is _UNSETARG:
            domains = output_space.get_domains()
        self._create_field_output_objs(
            name, domains, output_space, output_func, output_objs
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
            for name in self.dofs:
                self.dofs[name].link_dof(self._model, block_id, comp_name)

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
