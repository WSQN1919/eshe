from __future__ import annotations

import csv
import math
from pathlib import Path

import basix
import basix.ufl
import gmsh
import ufl
from dolfinx import fem, io, mesh
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI
from petsc4py import PETSc


SIDE_MM = 10.0
HOLE_DIAMETER_MM = 6.0
YOUNG_MODULUS_MPA = 3.0
POISSON_RATIO = 0.49
GAS_AMBIENT_PRESSURE_MPA = 0.101325
GAS_POLYTROPIC_EXPONENT = 1.0
GAS_PRESSURE_TOLERANCE_MPA = 1e-5
GAS_PRESSURE_MAX_ITERATIONS = 30
GAS_PRESSURE_RELAXATION = 0.5
MAX_COMPRESSION_MM = 5.0
INITIAL_INCREMENT_MM = 0.25
MIN_INCREMENT_MM = 0.0078125
CROSS_SECTION_CELLS_PER_EDGE = 4
AXIAL_CELLS = 10

TAG_BOTTOM = 1
TAG_TOP = 2
TAG_HOLE = 3
TAG_OUTER = 4
TAG_SILICONE = 5


def create_mesh(comm: MPI.Intracomm):
    rank = comm.rank
    gmsh.initialize()
    if rank == 0:
        gmsh.model.add("sealed_gas_q1_p0_q1_hex")
        gmsh.option.setNumber("General.Terminal", 0)
        geo = gmsh.model.geo

        center = SIDE_MM / 2.0
        radius = HOLE_DIAMETER_MM / 2.0
        inner_points: list[int] = []
        outer_points: list[int] = []
        for index in range(8):
            angle = index * math.pi / 4.0
            inner_points.append(
                geo.addPoint(
                    center + radius * math.cos(angle),
                    center + radius * math.sin(angle),
                    0.0,
                )
            )
            if index % 2 == 0:
                outer_points.append(
                    geo.addPoint(
                        center + center * math.cos(angle),
                        center + center * math.sin(angle),
                        0.0,
                    )
                )
            else:
                outer_x = SIDE_MM if index in (1, 7) else 0.0
                outer_y = SIDE_MM if index in (1, 3) else 0.0
                outer_points.append(geo.addPoint(outer_x, outer_y, 0.0))

        center_point = geo.addPoint(center, center, 0.0)
        inner_arcs = [
            geo.addCircleArc(
                inner_points[index],
                center_point,
                inner_points[(index + 1) % 8],
            )
            for index in range(8)
        ]
        radial_curves = [
            geo.addLine(inner_points[index], outer_points[index])
            for index in range(8)
        ]
        outer_curves = [
            geo.addLine(outer_points[index], outer_points[(index + 1) % 8])
            for index in range(8)
        ]
        cross_section_surfaces: list[int] = []
        for index in range(8):
            loop = geo.addCurveLoop(
                [
                    outer_curves[index],
                    -radial_curves[(index + 1) % 8],
                    -inner_arcs[index],
                    radial_curves[index],
                ]
            )
            cross_section_surfaces.append(geo.addPlaneSurface([loop]))

        geo.synchronize()
        geo.extrude(
            [(2, surface) for surface in cross_section_surfaces],
            0.0,
            0.0,
            SIDE_MM,
        )
        geo.synchronize()

        for _, curve in gmsh.model.getEntities(1):
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(1, curve)
            is_vertical = (
                abs(x1 - x0) < 1e-8
                and abs(y1 - y0) < 1e-8
                and z1 - z0 > SIDE_MM - 1e-6
            )
            nodes = (
                AXIAL_CELLS + 1
                if is_vertical
                else CROSS_SECTION_CELLS_PER_EDGE + 1
            )
            gmsh.model.mesh.setTransfiniteCurve(curve, nodes)

        volumes = [tag for dim, tag in gmsh.model.getEntities(3) if dim == 3]
        surfaces = [tag for dim, tag in gmsh.model.getEntities(2) if dim == 2]
        for surface in surfaces:
            gmsh.model.mesh.setTransfiniteSurface(surface)
            gmsh.model.mesh.setRecombine(2, surface)
        for volume in volumes:
            gmsh.model.mesh.setTransfiniteVolume(volume)
        gmsh.option.setNumber("Mesh.RecombineAll", 1)

        bottom: list[int] = []
        top: list[int] = []
        hole: list[int] = []
        outer: list[int] = []
        tolerance = 1e-6
        for surface in surfaces:
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(2, surface)
            if abs(z0) < tolerance and abs(z1) < tolerance:
                bottom.append(surface)
            elif abs(z0 - SIDE_MM) < tolerance and abs(z1 - SIDE_MM) < tolerance:
                top.append(surface)
            elif z0 <= tolerance and z1 >= SIDE_MM - tolerance:
                within_bore_bounds = (
                    x0 >= center - radius - tolerance
                    and x1 <= center + radius + tolerance
                    and y0 >= center - radius - tolerance
                    and y1 <= center + radius + tolerance
                )
                on_box_boundary = (
                    (abs(x0) < tolerance and abs(x1) < tolerance)
                    or (
                        abs(x0 - SIDE_MM) < tolerance
                        and abs(x1 - SIDE_MM) < tolerance
                    )
                    or (abs(y0) < tolerance and abs(y1) < tolerance)
                    or (
                        abs(y0 - SIDE_MM) < tolerance
                        and abs(y1 - SIDE_MM) < tolerance
                    )
                )
                if within_bore_bounds:
                    hole.append(surface)
                elif on_box_boundary:
                    outer.append(surface)

        if not bottom or not top or len(hole) != 8 or not outer:
            raise RuntimeError(
                "Could not identify all hex-mesh boundary groups: "
                f"bottom={bottom}, top={top}, hole={hole}, outer={outer}"
            )

        physical_groups = [
            (2, bottom, TAG_BOTTOM, "bottom"),
            (2, top, TAG_TOP, "top"),
            (2, hole, TAG_HOLE, "hole"),
            (2, outer, TAG_OUTER, "outer"),
            (3, volumes, TAG_SILICONE, "silicone"),
        ]
        for dim, entities, tag, name in physical_groups:
            gmsh.model.addPhysicalGroup(dim, entities, tag)
            gmsh.model.setPhysicalName(dim, tag, name)

        gmsh.model.mesh.generate(3)
        element_types, element_tags, _ = gmsh.model.mesh.getElements(3)
        cell_names = [
            gmsh.model.mesh.getElementProperties(element_type)[0]
            for element_type in element_types
        ]
        if not cell_names or any(name != "Hexahedron 8" for name in cell_names):
            raise RuntimeError(f"Expected only linear hexahedra, got {cell_names}")

    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, rank=0, gdim=3)
    gmsh.finalize()
    if mesh_data.mesh.topology.cell_type != mesh.CellType.hexahedron:
        raise RuntimeError(
            f"Expected a hexahedral mesh, got {mesh_data.mesh.topology.cell_type}"
        )
    return mesh_data


def main() -> None:
    comm = MPI.COMM_WORLD
    mesh_data = create_mesh(comm)
    domain = mesh_data.mesh
    facet_tags = mesh_data.facet_tags
    cell_tags = mesh_data.cell_tags
    if facet_tags is None or cell_tags is None:
        raise RuntimeError("Gmsh import did not produce physical mesh tags")

    hex_cell = basix.CellType.hexahedron
    displacement_element = basix.ufl.element(
        "Q", hex_cell, 1, shape=(3,)
    )
    pressure_element = basix.ufl.element("DG", hex_cell, 0)
    log_volume_element = basix.ufl.element("Q", hex_cell, 1)
    mixed_element = basix.ufl.mixed_element(
        [displacement_element, pressure_element, log_volume_element]
    )
    W = fem.functionspace(domain, mixed_element)
    state = fem.Function(W, name="mixed_state")
    displacement, pressure, log_volume_strain = ufl.split(state)

    facet_dim = domain.topology.dim - 1
    bottom_facets = facet_tags.find(TAG_BOTTOM)
    top_facets = facet_tags.find(TAG_TOP)
    displacement_space, _ = W.sub(0).collapse()
    bottom_dofs = fem.locate_dofs_topological(
        (W.sub(0), displacement_space), facet_dim, bottom_facets
    )
    bottom_value = fem.Function(displacement_space)
    bottom_bc = fem.dirichletbc(bottom_value, bottom_dofs, W.sub(0))
    top_component_space, _ = W.sub(0).sub(2).collapse()
    top_dofs = fem.locate_dofs_topological(
        (W.sub(0).sub(2), top_component_space), facet_dim, top_facets
    )
    top_value = fem.Function(top_component_space)
    top_bc = fem.dirichletbc(top_value, top_dofs, W.sub(0).sub(2))
    bcs = [bottom_bc, top_bc]

    mu = YOUNG_MODULUS_MPA / (2.0 * (1.0 + POISSON_RATIO))
    bulk_modulus = YOUNG_MODULUS_MPA / (3.0 * (1.0 - 2.0 * POISSON_RATIO))
    identity = ufl.Identity(3)
    deformation_gradient = ufl.variable(identity + ufl.grad(displacement))
    right_cauchy_green = deformation_gradient.T * deformation_gradient
    jacobian = ufl.det(deformation_gradient)
    log_jacobian = ufl.ln(jacobian)

    isochoric_energy = (mu / 2.0) * (
        jacobian ** (-2.0 / 3.0) * ufl.tr(right_cauchy_green) - 3.0
    )
    # Three-field Q1-P0-Q1: u is Q1, p is P0, and the Q1 scalar is log(J).
    mixed_energy = (
        isochoric_energy
        + pressure * (log_jacobian - log_volume_strain)
        + (bulk_modulus / 2.0) * log_volume_strain**2
    )

    gas_pressure = fem.Constant(domain, PETSc.ScalarType(0.0))
    current_position = ufl.SpatialCoordinate(domain) + displacement
    axis_center = ufl.as_vector((SIDE_MM / 2.0, SIDE_MM / 2.0, 0.0))
    reference_normal = ufl.FacetNormal(domain)
    cavity_volume_density = -0.5 * ufl.dot(
        current_position - axis_center,
        jacobian * ufl.inv(deformation_gradient).T * reference_normal,
    )

    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    cavity_volume_form = fem.form(cavity_volume_density * ds(TAG_HOLE))
    potential = (
        mixed_energy * dx(TAG_SILICONE)
        - gas_pressure * cavity_volume_density * ds(TAG_HOLE)
    )
    residual = ufl.derivative(potential, state, ufl.TestFunction(W))
    jacobian_form = ufl.derivative(
        residual, state, ufl.TrialFunction(W)
    )

    problem = NonlinearProblem(
        residual,
        state,
        bcs=bcs,
        J=jacobian_form,
        petsc_options_prefix="q1_p0_q1_hex_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "bt",
            "snes_rtol": 1e-8,
            "snes_atol": 1e-9,
            "snes_max_it": 25,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
    )

    local_initial_volume = fem.assemble_scalar(cavity_volume_form)
    initial_cavity_volume = comm.allreduce(local_initial_volume, op=MPI.SUM)
    if initial_cavity_volume <= 0.0:
        raise RuntimeError(
            f"Invalid initial cavity volume: {initial_cavity_volume} mm^3"
        )

    output_dir = Path(__file__).resolve().parent / "results"
    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    result_name = "gas_q1p0q1_hex"
    xdmf_path = output_dir / f"{result_name}.xdmf"
    csv_path = output_dir / f"{result_name}.csv"
    if comm.rank == 0:
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "compression_mm",
                "reaction_N",
                "silicone_reaction_N",
                "gas_gauge_pressure_MPa",
                "gas_cap_force_N",
                "cavity_volume_mm3",
                "pressure_iterations",
                "newton_iterations",
                "load_increment_mm",
                "snes_reason",
                "linear_solver_reason",
            ]
        )
    else:
        csv_file = None
        csv_writer = None

    first_piola_silicone = ufl.diff(
        isochoric_energy + pressure * log_jacobian,
        deformation_gradient,
    )
    top_traction = first_piola_silicone[2, 2] * ds(TAG_TOP)

    load = 0.0
    increment = INITIAL_INCREMENT_MM
    stopped_early = False
    with io.XDMFFile(comm, str(xdmf_path), "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_meshtags(cell_tags, domain.geometry)
        while load < MAX_COMPRESSION_MM - 1e-12:
            target = min(load + increment, MAX_COMPRESSION_MM)
            previous_solution = state.x.array.copy()
            previous_pressure = float(gas_pressure.value)
            top_value.x.array[:] = PETSc.ScalarType(-target)
            top_value.x.scatter_forward()

            pressure_iterations = 0
            current_volume = initial_cavity_volume
            pressure_converged = False
            solve_failed = False
            for pressure_iterations in range(
                1, GAS_PRESSURE_MAX_ITERATIONS + 1
            ):
                problem.solve()
                state.x.scatter_forward()
                reason = problem.solver.getConvergedReason()
                iterations = problem.solver.getIterationNumber()
                linear_reason = problem.solver.getKSP().getConvergedReason()
                if reason <= 0:
                    solve_failed = True
                    break

                local_volume = fem.assemble_scalar(cavity_volume_form)
                current_volume = comm.allreduce(local_volume, op=MPI.SUM)
                if current_volume <= 0.0:
                    raise RuntimeError(
                        f"Invalid cavity volume at {target:.4f} mm: "
                        f"{current_volume} mm^3"
                    )
                candidate_pressure = GAS_AMBIENT_PRESSURE_MPA * (
                    (initial_cavity_volume / current_volume)
                    ** GAS_POLYTROPIC_EXPONENT
                    - 1.0
                )
                old_pressure = float(gas_pressure.value)
                if (
                    abs(candidate_pressure - old_pressure)
                    <= GAS_PRESSURE_TOLERANCE_MPA
                ):
                    gas_pressure.value = PETSc.ScalarType(candidate_pressure)
                    pressure_converged = True
                    break
                gas_pressure.value = PETSc.ScalarType(
                    old_pressure
                    + GAS_PRESSURE_RELAXATION
                    * (candidate_pressure - old_pressure)
                )

            if solve_failed or not pressure_converged:
                state.x.array[:] = previous_solution
                state.x.scatter_forward()
                gas_pressure.value = PETSc.ScalarType(previous_pressure)
                next_increment = increment / 2.0
                if next_increment < MIN_INCREMENT_MM:
                    stopped_early = True
                    if comm.rank == 0:
                        if solve_failed:
                            failure = (
                                f"Newton did not converge at {target:.4f} mm "
                                f"(SNES={reason}, KSP={linear_reason}, "
                                f"iterations={iterations})"
                            )
                        else:
                            failure = (
                                "gas-pressure fixed point did not converge "
                                f"after {pressure_iterations} iterations"
                            )
                        print(
                            f"Stopping at {load:.4f} mm: {failure} even after "
                            f"reducing the increment to {increment:.5f} mm.",
                            flush=True,
                        )
                    break
                increment = next_increment
                if comm.rank == 0:
                    if solve_failed:
                        print(
                            f"Newton failed at {target:.4f} mm (SNES={reason}); "
                            f"KSP reason={linear_reason}; retrying with "
                            f"{increment:.5f} mm increments",
                            flush=True,
                        )
                    else:
                        print(
                            f"Gas-pressure iteration failed at {target:.4f} mm; "
                            f"retrying with {increment:.5f} mm increments",
                            flush=True,
                        )
                continue

            load = target
            local_silicone_reaction = fem.assemble_scalar(
                fem.form(top_traction)
            )
            silicone_reaction = -comm.allreduce(
                local_silicone_reaction, op=MPI.SUM
            )
            gas_gauge_pressure = float(gas_pressure.value)
            gas_cap_force = (
                gas_gauge_pressure
                * math.pi
                * (HOLE_DIAMETER_MM / 2.0) ** 2
            )
            reaction_force = silicone_reaction + gas_cap_force

            if comm.rank == 0 and csv_writer is not None:
                csv_writer.writerow(
                    [
                        f"{load:.8g}",
                        f"{reaction_force:.8g}",
                        f"{silicone_reaction:.8g}",
                        f"{gas_gauge_pressure:.8g}",
                        f"{gas_cap_force:.8g}",
                        f"{current_volume:.8g}",
                        pressure_iterations,
                        iterations,
                        increment,
                        reason,
                        linear_reason,
                    ]
                )
                csv_file.flush()

            displacement_out = state.sub(0).collapse()
            displacement_out.name = "displacement"
            pressure_out = state.sub(1).collapse()
            pressure_out.name = "pressure"
            log_volume_out = state.sub(2).collapse()
            log_volume_out.name = "log_volume_strain"
            xdmf.write_function(displacement_out, load)
            xdmf.write_function(pressure_out, load)
            xdmf.write_function(log_volume_out, load)
            if comm.rank == 0:
                print(
                    f"Compression {load:.3f} mm: reaction "
                    f"{reaction_force:.3f} N ({iterations} Newton, "
                    f"{pressure_iterations} pressure iterations; gauge "
                    f"pressure {gas_gauge_pressure:.5f} MPa)",
                    flush=True,
                )

    if csv_file is not None:
        csv_file.close()
    if comm.rank == 0:
        if stopped_early:
            print(f"Last converged compression: {load:.4f} mm")
        else:
            print(f"Reached target compression: {load:.4f} mm")
        print(f"ParaView time series: {xdmf_path}")
        print(f"Force-displacement data: {csv_path}")


if __name__ == "__main__":
    main()
