import amigo as am
import numpy as np
from .mesh import Mesh
from .element import FiniteElement, FiniteElementOutput, FiniteElementFieldOutput
from .fem_space import Space, SolutionSpace, Formulation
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
        soln_space: SolutionSpace,
        geo_space: SolutionSpace,
        data_space: SolutionSpace | None = None,
        formulation: Formulation = Formulation.POTENTIAL,
    ):
        self.mesh = mesh
        self.soln_space = soln_space
        self.data_space = data_space
        self.geo_space = geo_space
        self.formulation = formulation

        # Set up constraints to be linked
        kind = ["input"]
        if self.formulation == Formulation.WEAK:
            kind.append("multiplier")

        # Initialize Dofs
        self.soln_dof = DegreesOfFreedom(self.mesh, self.soln_space, kind=kind)
        self.geo_dof = DegreesOfFreedom(self.mesh, self.geo_space, kind="data")
        if self.data_space is not None:
            self.data_dof = DegreesOfFreedom(self.mesh, self.data_space, kind="data")
        else:
            self.data_dof = None

        # Initialize the model
        self._model = am.Model(module_name)

        # Add the degrees of freedom to the model
        self.soln_dof.add_source(self._model)
        self.geo_dof.add_source(self._model)
        if self.data_dof is not None:
            self.data_dof.add_source(self._model)

        # Extract any dirichlet boundary conditions direct from the DofHandler.
        # These are set in the input file
        dof_handler = self.soln_dof.get_dof_handler()
        bcs = dof_handler.get_dirichlet_bcs()
        if len(bcs) > 0:
            for name in bcs:
                comp_name = self.soln_space.get_component_name(name)
                self._model.add_fixed(f"{comp_name}.{name}", bcs[name].dofs)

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

            # Get the basis objects for the element type
            test_basis = None
            if self.formulation == Formulation.WEAK:
                test_basis = make_basis(self.soln_space, ctype, kind="multiplier")

            soln_basis = make_basis(self.soln_space, ctype, kind="input")
            geo_basis = make_basis(self.geo_space, ctype, kind="data")
            data_basis = None
            if self.data_space is not None:
                data_basis = make_basis(self.data_space, ctype, kind="data")

            # Get the quadrature rule
            quadrature = make_quadrature(self.soln_space, ctype)

            # Create the element object
            obj = FiniteElement(
                elem_name,
                soln_basis,
                data_basis,
                geo_basis,
                quadrature,
                integrand,
                test_basis=test_basis,
            )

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

        # Get the dof handler
        dof_handler = self.soln_dof.get_dof_handler()

        # Add the element component objects
        block_ids = self.mesh.get_block_ids(domains)

        for block_id in block_ids:
            ctype = self.mesh.get_cell_type(block_id)

            elem = elem_objs[ctype]
            comp_name = f"Element{name}{ctype.name}{block_id}"

            # Add the element/component
            nelems = self.mesh.get_num_elements(block_id)
            self._model.add_component(comp_name, nelems, elem)

            # Link all the element dof to the component
            self.soln_dof.link_dof(self._model, block_id, comp_name)
            self.geo_dof.link_dof(self._model, block_id, comp_name)
            if self.data_dof is not None:
                self.data_dof.link_dof(self._model, block_id, comp_name)

            # Set the element signs if relevant
            for space in self.soln_space.get_spaces():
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

        # Get the handler for the boundary conditions
        dof_handler = self.soln_dof.get_dof_handler()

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

            # Get the basis objects for the element type
            soln_basis = make_basis(self.soln_space, ctype, kind="input")
            geo_basis = make_basis(self.geo_space, ctype, kind="data")
            data_basis = None
            if self.data_space is not None:
                data_basis = make_basis(self.data_space, ctype, kind="data")

            # Create the quadrature instance
            quadrature = make_quadrature(self.soln_space, ctype)

            # Create the output object
            obj = FiniteElementOutput(
                elem_name,
                soln_basis,
                data_basis,
                geo_basis,
                quadrature,
                output_names,
                output_func,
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

        # Add the outputs component
        self._model.add_component(name, 1, DofSource(output_names=output_names))

        self._create_output_objs(name, domains, output_names, output_func, output_objs)

        block_ids = self.mesh.get_block_ids(domains)

        for block_id in block_ids:
            ctype = self.mesh.get_cell_type(block_id)
            obj = output_objs[ctype]
            comp_name = f"ElementOutput{name}{ctype.name}{block_id}"

            # Add the element/component
            nelems = self.mesh.get_num_elements(block_id)
            self._model.add_component(comp_name, nelems, obj)

            # Link all the element dof to the component
            self.soln_dof.link_dof(self._model, block_id, comp_name)
            self.geo_dof.link_dof(self._model, block_id, comp_name)
            if self.data_dof is not None:
                self.data_dof.link_dof(self._model, block_id, comp_name)

            # Link the outputs
            for out_name in output_names:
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
            soln_basis = make_basis(self.soln_space, ctype, kind="input")
            geo_basis = make_basis(self.geo_space, ctype, kind="data")
            data_basis = None
            if self.data_space is not None:
                data_basis = make_basis(self.data_space, ctype, kind="data")

            output_basis = make_basis(output_space, ctype, kind="output")

            # Create the output object
            obj = FiniteElementFieldOutput(
                elem_name,
                soln_basis,
                data_basis,
                geo_basis,
                output_basis,
                output_func,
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
        # Create the output dof
        output_dof = DegreesOfFreedom(self.mesh, output_space, kind=["output"])
        output_dof.add_source(self._model)

        # Figure out which elements need to be created
        if domains is _UNSETARG:
            domains = output_space.get_domains()
        self._create_field_output_objs(
            name, domains, output_space, output_func, output_objs
        )

        # Add the element component objects
        block_ids = self.mesh.get_block_ids(domains)

        for block_id in block_ids:
            ctype = self.mesh.get_cell_type(block_id)

            elem = output_objs[ctype]
            comp_name = f"ElementFieldOutput{name}{ctype.name}{block_id}"

            # Add the element/component
            nelems = self.mesh.get_num_elements(block_id)
            self._model.add_component(comp_name, nelems, elem)

            # Link all the element dof to the component
            self.soln_dof.link_dof(self._model, block_id, comp_name)
            self.geo_dof.link_dof(self._model, block_id, comp_name)
            if self.data_dof is not None:
                self.data_dof.link_dof(self._model, block_id, comp_name)

            # Link the output dof
            output_dof.link_dof(self._model, block_id, comp_name)

        return

    def create_model(self):
        """Create and return the Amigo model"""

        # Set the node locations directly
        spatial_dim = self.mesh.get_spatial_dim()
        spatial_names = ["x", "y", "z"][:spatial_dim]

        # Get the first (and what should be the only) function space
        geo_space = self.geo_space.get_spaces()[0]
        coords = self.geo_dof.get_coordinates()
        for k, name in enumerate(self.geo_space.get_names(geo_space)):
            if name in spatial_names:
                self._model.set_data(f"geo.{name}", coords[:, k])

        model = self._model
        self._model = None

        return model
