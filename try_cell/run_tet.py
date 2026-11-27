from __future__ import annotations

import csv
from pathlib import Path

import gmsh
import numpy as np
import ufl
from dolfinx import fem, io
from dolfinx.fem.petsc import NonlinearProblem
from dolfinx.io import gmsh as gmshio
from mpi4py import MPI
from petsc4py import PETSc


# Geometry and material use mm, N, and MPa (1 MPa = 1 N/mm^2).
SIDE_MM = 10.0
HOLE_DIAMETER_MM = 6.0
YOUNG_MODULUS_MPA = 3.0
POISSON_RATIO = 0.49
# The sealed-gas model assumes the loading platens seal both bore openings.
USE_AIR_FILLER = False
USE_SEALED_GAS = True
AIR_FILLER_MODULUS_MPA = 0.01
AIR_FILLER_POISSON_RATIO = 0.49
GAS_AMBIENT_PRESSURE_MPA = 0.101325
GAS_POLYTROPIC_EXPONENT = 1.0
GAS_PRESSURE_TOLERANCE_MPA = 1e-5
GAS_PRESSURE_MAX_ITERATIONS = 30
GAS_PRESSURE_RELAXATION = 0.5
MAX_COMPRESSION_MM = 5.0
INITIAL_INCREMENT_MM = 0.25
MIN_INCREMENT_MM = 0.0078125
ELEMENT_ORDER = 1
MESH_SIZE_NEAR_HOLE_MM = 1.0
MESH_SIZE_FAR_MM = 2.5

TAG_BOTTOM = 1
TAG_HOLE = 3
TAG_OUTER = 4
TAG_SILICONE = 5
TAG_AIR_FILLER = 6
TAG_TOP_SILICONE = 7
TAG_TOP_AIR_FILLER = 8


def create_mesh(comm: MPI.Intracomm):
    if USE_AIR_FILLER and USE_SEALED_GAS:
        raise ValueError("Select either the soft filler or sealed-gas model, not both")
    rank = comm.rank
    gmsh.initialize()
    if rank == 0:
        if USE_SEALED_GAS:
            model_name = "sealed_gas_isothermal"
        elif USE_AIR_FILLER:
            model_name = "sealed_air_approximation"
        else:
            model_name = "straight_hole_void"
        gmsh.model.add(model_name)
        gmsh.option.setNumber("General.Terminal", 0)

        radius = HOLE_DIAMETER_MM / 2.0
        box = gmsh.model.occ.addBox(0.0, 0.0, 0.0, SIDE_MM, SIDE_MM, SIDE_MM)
        bore = gmsh.model.occ.addCylinder(
            SIDE_MM / 2.0, SIDE_MM / 2.0, 0.0, 0.0, 0.0, SIDE_MM, radius
        )
        if USE_AIR_FILLER:
            _, mapping = gmsh.model.occ.fragment([(3, box)], [(3, bore)])
            filler_volumes = [tag for dim, tag in mapping[1] if dim == 3]
            silicone_volumes = [
                tag
                for dim, tag in mapping[0]
                if dim == 3 and tag not in filler_volumes
            ]
        else:
            volumes, _ = gmsh.model.occ.cut([(3, box)], [(3, bore)])
            silicone_volumes = [tag for dim, tag in volumes if dim == 3]
            filler_volumes = []
        gmsh.model.occ.synchronize()

        expected_filler_count = 1 if USE_AIR_FILLER else 0
        if len(filler_volumes) != expected_filler_count or len(silicone_volumes) != 1:
            raise RuntimeError(
                "Unexpected material volume partition; "
                f"silicone={silicone_volumes}, filler={filler_volumes}"
            )

        bottom: list[int] = []
        top_silicone: list[int] = []
        top_air_filler: list[int] = []
        hole: list[int] = []
        outer: list[int] = []
        tol = 1e-6
        center = SIDE_MM / 2.0
        for _, surface in gmsh.model.getEntities(2):
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(2, surface)
            if abs(z0) < tol and abs(z1) < tol:
                bottom.append(surface)
            elif abs(z0 - SIDE_MM) < tol and abs(z1 - SIDE_MM) < tol:
                if USE_AIR_FILLER and (
                    x0 >= center - radius - tol
                    and x1 <= center + radius + tol
                    and y0 >= center - radius - tol
                    and y1 <= center + radius + tol
                ):
                    top_air_filler.append(surface)
                else:
                    top_silicone.append(surface)
            elif (
                x0 >= center - radius - tol
                and x1 <= center + radius + tol
                and y0 >= center - radius - tol
                and y1 <= center + radius + tol
                and z0 <= tol
                and z1 >= SIDE_MM - tol
            ):
                hole.append(surface)
            else:
                outer.append(surface)

        if (
            not bottom
            or not top_silicone
            or (USE_AIR_FILLER and not top_air_filler)
            or not hole
            or not outer
        ):
            raise RuntimeError(
                "Could not identify all physical boundary groups: "
                "bottom="
                f"{bottom}, top_silicone={top_silicone}, "
                f"top_air_filler={top_air_filler}, hole={hole}, outer={outer}"
            )

        physical_groups = [
            (2, bottom, TAG_BOTTOM, "bottom"),
            (2, top_silicone, TAG_TOP_SILICONE, "top_silicone"),
            (2, hole, TAG_HOLE, "hole"),
            (2, outer, TAG_OUTER, "outer"),
            (3, silicone_volumes, TAG_SILICONE, "silicone"),
        ]
        if USE_AIR_FILLER:
            physical_groups.extend(
                [
                    (2, top_air_filler, TAG_TOP_AIR_FILLER, "top_air_filler"),
                    (3, filler_volumes, TAG_AIR_FILLER, "air_filler"),
                ]
            )
        for dim, entities, tag, name in physical_groups:
            gmsh.model.addPhysicalGroup(dim, entities, tag)
            gmsh.model.setPhysicalName(dim, tag, name)

        distance = gmsh.model.mesh.field.add("Distance")
        gmsh.model.mesh.field.setNumbers(distance, "SurfacesList", hole)
        threshold = gmsh.model.mesh.field.add("Threshold")
        gmsh.model.mesh.field.setNumber(threshold, "InField", distance)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMin", MESH_SIZE_NEAR_HOLE_MM)
        gmsh.model.mesh.field.setNumber(threshold, "SizeMax", MESH_SIZE_FAR_MM)
        gmsh.model.mesh.field.setNumber(threshold, "DistMin", 0.5)
        gmsh.model.mesh.field.setNumber(threshold, "DistMax", 3.0)
        gmsh.model.mesh.field.setAsBackgroundMesh(threshold)
        gmsh.option.setNumber("Mesh.MeshSizeMin", MESH_SIZE_NEAR_HOLE_MM)
        gmsh.option.setNumber("Mesh.MeshSizeMax", MESH_SIZE_FAR_MM)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.model.mesh.generate(3)
        gmsh.model.mesh.setOrder(ELEMENT_ORDER)

    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, rank=0, gdim=3)
    gmsh.finalize()
    return mesh_data


def main() -> None:
    comm = MPI.COMM_WORLD
    mesh_data = create_mesh(comm)
    domain = mesh_data.mesh
    facet_tags = mesh_data.facet_tags
    cell_tags = mesh_data.cell_tags
    if facet_tags is None or cell_tags is None:
        raise RuntimeError("Gmsh import did not produce physical mesh tags")

    V = fem.functionspace(domain, ("Lagrange", ELEMENT_ORDER, (3,)))
    displacement = fem.Function(V, name="displacement")
    zero = fem.Function(V)

    facet_dim = domain.topology.dim - 1
    bottom_facets = facet_tags.find(TAG_BOTTOM)
    top_silicone_facets = facet_tags.find(TAG_TOP_SILICONE)
    if USE_AIR_FILLER:
        top_facets = np.concatenate(
            (top_silicone_facets, facet_tags.find(TAG_TOP_AIR_FILLER))
        )
    else:
        top_facets = top_silicone_facets
    bottom_dofs = fem.locate_dofs_topological(V, facet_dim, bottom_facets)
    top_z_dofs = fem.locate_dofs_topological(V.sub(2), facet_dim, top_facets)
    top_displacement = fem.Constant(domain, PETSc.ScalarType(0.0))
    bcs = [
        fem.dirichletbc(zero, bottom_dofs),
        fem.dirichletbc(top_displacement, top_z_dofs, V.sub(2)),
    ]

    mu = YOUNG_MODULUS_MPA / (2.0 * (1.0 + POISSON_RATIO))
    lame_lambda = (
        YOUNG_MODULUS_MPA
        * POISSON_RATIO
        / ((1.0 + POISSON_RATIO) * (1.0 - 2.0 * POISSON_RATIO))
    )
    identity = ufl.Identity(3)
    deformation_gradient = ufl.variable(identity + ufl.grad(displacement))
    right_cauchy_green = deformation_gradient.T * deformation_gradient
    jacobian = ufl.det(deformation_gradient)
    log_jacobian = ufl.ln(jacobian)
    gas_pressure = fem.Constant(domain, PETSc.ScalarType(0.0))
    cavity_volume_form = None
    if USE_SEALED_GAS:
        current_position = ufl.SpatialCoordinate(domain) + displacement
        axis_center = ufl.as_vector((SIDE_MM / 2.0, SIDE_MM / 2.0, 0.0))
        reference_normal = ufl.FacetNormal(domain)
        # End-cap flux vanishes because the platens keep both openings planar.
        cavity_volume_density = -0.5 * ufl.dot(
            current_position - axis_center,
            jacobian * ufl.inv(deformation_gradient).T * reference_normal,
        )
    silicone_energy = (
        (mu / 2.0) * (ufl.tr(right_cauchy_green) - 3.0)
        - mu * log_jacobian
        + (lame_lambda / 2.0) * log_jacobian**2
    )
    air_mu = AIR_FILLER_MODULUS_MPA / (
        2.0 * (1.0 + AIR_FILLER_POISSON_RATIO)
    )
    air_lambda = (
        AIR_FILLER_MODULUS_MPA
        * AIR_FILLER_POISSON_RATIO
        / (
            (1.0 + AIR_FILLER_POISSON_RATIO)
            * (1.0 - 2.0 * AIR_FILLER_POISSON_RATIO)
        )
    )
    air_energy = (
        (air_mu / 2.0) * (ufl.tr(right_cauchy_green) - 3.0)
        - air_mu * log_jacobian
        + (air_lambda / 2.0) * log_jacobian**2
    )
    first_piola_silicone = ufl.diff(silicone_energy, deformation_gradient)
    first_piola_air = ufl.diff(air_energy, deformation_gradient)
    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    if USE_SEALED_GAS:
        cavity_volume_form = fem.form(cavity_volume_density * ds(TAG_HOLE))
    potential = silicone_energy * dx(TAG_SILICONE)
    if USE_AIR_FILLER:
        potential += air_energy * dx(TAG_AIR_FILLER)
    if USE_SEALED_GAS:
        potential -= gas_pressure * cavity_volume_density * ds(TAG_HOLE)
    residual = ufl.derivative(potential, displacement, ufl.TestFunction(V))
    jacobian_form = ufl.derivative(residual, displacement, ufl.TrialFunction(V))

    problem = NonlinearProblem(
        residual,
        displacement,
        bcs=bcs,
        J=jacobian_form,
        petsc_options_prefix="sealed_air_approx_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "bt",
            "snes_rtol": 1e-8,
            "snes_atol": 1e-9,
            "snes_max_it": 20,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "superlu_dist",
        },
    )
    initial_cavity_volume = None
    if USE_SEALED_GAS and cavity_volume_form is not None:
        local_volume = fem.assemble_scalar(cavity_volume_form)
        initial_cavity_volume = comm.allreduce(local_volume, op=MPI.SUM)
        if initial_cavity_volume <= 0.0:
            raise RuntimeError(
                f"Invalid initial cavity volume: {initial_cavity_volume} mm^3"
            )
    output_dir = Path(__file__).resolve().parent / "results"
    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    element_name = f"p{ELEMENT_ORDER}"
    if USE_SEALED_GAS:
        result_name = f"gas_{element_name}"
    elif USE_AIR_FILLER:
        result_name = f"soft_fill_{element_name}"
    else:
        result_name = f"void_{element_name}"
    if ELEMENT_ORDER == 1:
        result_name += "_refined"
    result_name += "_run"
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

    load = 0.0
    increment = INITIAL_INCREMENT_MM
    stopped_early = False
    with io.XDMFFile(comm, str(xdmf_path), "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_meshtags(cell_tags, domain.geometry)
        while load < MAX_COMPRESSION_MM - 1e-12:
            target = min(load + increment, MAX_COMPRESSION_MM)
            previous_solution = displacement.x.array.copy()
            previous_pressure = float(gas_pressure.value)
            top_displacement.value = PETSc.ScalarType(-target)
            pressure_iterations = 0
            current_volume = (
                initial_cavity_volume if initial_cavity_volume is not None else 0.0
            )
            pressure_converged = not USE_SEALED_GAS
            solve_failed = False
            pressure_iterations_limit = (
                GAS_PRESSURE_MAX_ITERATIONS if USE_SEALED_GAS else 1
            )
            for pressure_iterations in range(1, pressure_iterations_limit + 1):
                problem.solve()
                displacement.x.scatter_forward()

                reason = problem.solver.getConvergedReason()
                iterations = problem.solver.getIterationNumber()
                linear_reason = problem.solver.getKSP().getConvergedReason()
                if reason <= 0:
                    solve_failed = True
                    break

                if not USE_SEALED_GAS or cavity_volume_form is None:
                    pressure_converged = True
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
                displacement.x.array[:] = previous_solution
                displacement.x.scatter_forward()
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
            top_traction = first_piola_silicone[2, 2] * ds(TAG_TOP_SILICONE)
            if USE_AIR_FILLER:
                top_traction += first_piola_air[2, 2] * ds(TAG_TOP_AIR_FILLER)
            local_reaction = fem.assemble_scalar(fem.form(top_traction))
            silicone_reaction = -comm.allreduce(local_reaction, op=MPI.SUM)
            gas_gauge_pressure = float(gas_pressure.value)
            gas_cap_force = (
                gas_gauge_pressure
                * np.pi
                * (HOLE_DIAMETER_MM / 2.0) ** 2
                if USE_SEALED_GAS
                else 0.0
            )
            reaction = silicone_reaction + gas_cap_force
            xdmf.write_function(displacement, load)
            if comm.rank == 0 and csv_writer is not None:
                csv_writer.writerow(
                    [
                        f"{load:.8g}",
                        f"{reaction:.8g}",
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
                print(
                    f"Compression {load:.3f} mm: reaction {reaction:.3f} N "
                    f"({iterations} Newton, {pressure_iterations} pressure "
                    f"iterations; gas gauge pressure {gas_gauge_pressure:.5f} MPa)",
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
