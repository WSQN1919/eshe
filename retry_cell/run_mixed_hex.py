from __future__ import annotations

import csv
from datetime import datetime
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


TAG_BOTTOM = 1
TAG_TOP = 2
TAG_SIDE = 3
TAG_SOLID = 4


def read_float(prompt: str, default: float) -> float:
    while True:
        value = input(f"{prompt} [{default:g}]: ").strip()
        if not value:
            return default
        try:
            return float(value)
        except ValueError:
            print("请输入有效数字。")


def read_int(prompt: str, default: int) -> int:
    while True:
        value = input(f"{prompt} [{default}]: ").strip()
        if not value:
            return default
        try:
            return int(value)
        except ValueError:
            print("请输入整数。")


def read_parameters(comm: MPI.Intracomm) -> dict[str, float | int | str]:
    parameters: dict[str, float | int | str] | None = None
    if comm.rank == 0:
        print("单位：长度 mm，压力/弹性模量 MPa，计算力 N。")
        while True:
            shape_input = input("试样类型：c=圆柱，s=方柱 [c]: ").strip().lower()
            if shape_input in ("", "c", "s"):
                break
            print("请输入 c 或 s。")
        shape = "cylinder" if shape_input != "s" else "square_prism"
        if shape == "cylinder":
            radius = read_float("圆柱半径 r (mm)", 5.0)
            width = 2.0 * radius
        else:
            width = read_float("方柱边长 a (mm)", 10.0)
            radius = 0.0
        height = read_float("高度 h (mm)", 10.0)
        young_modulus = read_float("杨氏模量 E (MPa)", 3.0)
        poisson_ratio = read_float("泊松比 nu", 0.49)
        c01_c10_ratio = read_float("材料参数比值 C01/C10", 1.0)
        max_pressure = read_float("最大顶部压力 (MPa)", 0.1)
        pressure_steps = read_int("压力递增步数", 10)
        default_mesh_size = min(radius if radius > 0 else width, height) / 8.0
        mesh_size = read_float("目标网格尺寸 (mm，越小越细)", default_mesh_size)

        if width <= 0.0 or height <= 0.0:
            raise ValueError("试样尺寸必须为正数。")
        if young_modulus <= 0.0:
            raise ValueError("杨氏模量 E 必须为正数。")
        if not 0.0 <= poisson_ratio < 0.5:
            raise ValueError("橡胶材料的泊松比需满足 0 <= nu < 0.5。")
        if c01_c10_ratio < 0.0:
            raise ValueError("C01/C10 比值不能为负数。")
        if max_pressure <= 0.0 or pressure_steps < 1:
            raise ValueError("最大压力和递增步数必须为正数。")
        if mesh_size <= 0.0:
            raise ValueError("网格尺寸必须为正数。")

        parameters = {
            "shape": shape,
            "radius_mm": radius,
            "width_mm": width,
            "height_mm": height,
            "young_modulus_mpa": young_modulus,
            "poisson_ratio": poisson_ratio,
            "c01_c10_ratio": c01_c10_ratio,
            "max_pressure_mpa": max_pressure,
            "pressure_steps": pressure_steps,
            "mesh_size_mm": mesh_size,
            "run_id": datetime.now().strftime("%Y%m%d_%H%M%S"),
        }
    return comm.bcast(parameters, root=0)


def create_mesh(
    comm: MPI.Intracomm,
    parameters: dict[str, float | int | str],
    mesh_path: Path,
):
    rank = comm.rank
    gmsh.initialize()
    if rank == 0:
        gmsh.model.add(str(parameters["shape"]))
        gmsh.option.setNumber("General.Terminal", 0)
        geo = gmsh.model.occ
        height = float(parameters["height_mm"])
        if parameters["shape"] == "cylinder":
            volume = geo.addCylinder(
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                height,
                float(parameters["radius_mm"]),
            )
        else:
            width = float(parameters["width_mm"])
            volume = geo.addBox(
                -width / 2.0, -width / 2.0, 0.0, width, width, height
            )
        geo.synchronize()

        bottom: list[int] = []
        top: list[int] = []
        side: list[int] = []
        tolerance = 1e-6
        for _, surface in gmsh.model.getEntities(2):
            x0, y0, z0, x1, y1, z1 = gmsh.model.getBoundingBox(2, surface)
            if abs(z0) < tolerance and abs(z1) < tolerance:
                bottom.append(surface)
            elif abs(z0 - height) < tolerance and abs(z1 - height) < tolerance:
                top.append(surface)
            else:
                side.append(surface)
        if not bottom or not top or not side:
            raise RuntimeError(
                f"无法识别试样表面：bottom={bottom}, top={top}, side={side}"
            )

        gmsh.model.addPhysicalGroup(2, bottom, TAG_BOTTOM)
        gmsh.model.addPhysicalGroup(2, top, TAG_TOP)
        gmsh.model.addPhysicalGroup(2, side, TAG_SIDE)
        gmsh.model.addPhysicalGroup(3, [volume], TAG_SOLID)
        gmsh.model.setPhysicalName(2, TAG_BOTTOM, "bottom")
        gmsh.model.setPhysicalName(2, TAG_TOP, "top")
        gmsh.model.setPhysicalName(2, TAG_SIDE, "side")
        gmsh.model.setPhysicalName(3, TAG_SOLID, "solid")

        target_size = float(parameters["mesh_size_mm"])
        gmsh.option.setNumber("Mesh.MeshSizeMin", 0.65 * target_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", target_size)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 1)
        gmsh.model.mesh.generate(3)
        gmsh.write(str(mesh_path))

    mesh_data = gmshio.model_to_mesh(gmsh.model, comm, rank=0, gdim=3)
    gmsh.finalize()
    if mesh_data.mesh.topology.cell_type != mesh.CellType.tetrahedron:
        raise RuntimeError(
            f"预期四面体网格，实际为 {mesh_data.mesh.topology.cell_type}"
        )
    return mesh_data


def safe_number(value: float) -> str:
    return f"{value:g}".replace("-", "m").replace(".", "p")


def geometry_name(parameters: dict[str, float | int | str]) -> str:
    if parameters["shape"] == "cylinder":
        return f"cylinder_r{safe_number(float(parameters['radius_mm']))}"
    return f"square_a{safe_number(float(parameters['width_mm']))}"


def main() -> None:
    comm = MPI.COMM_WORLD
    parameters = read_parameters(comm)
    output_dir = Path(__file__).resolve().parent / "results"
    if comm.rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    comm.barrier()
    sample_name = (
        f"{geometry_name(parameters)}"
        f"_h{safe_number(float(parameters['height_mm']))}"
        f"_mesh{safe_number(float(parameters['mesh_size_mm']))}mm"
        f"_{parameters['run_id']}"
    )
    mesh_path = output_dir / f"mesh_{sample_name}.msh"
    if comm.rank == 0:
        print("开始生成四面体网格...", flush=True)
    mesh_data = create_mesh(comm, parameters, mesh_path)
    domain = mesh_data.mesh
    if comm.rank == 0:
        cell_count = domain.topology.index_map(domain.topology.dim).size_global
        print(f"网格生成完成：{cell_count} 个单元。", flush=True)
    facet_tags = mesh_data.facet_tags
    cell_tags = mesh_data.cell_tags
    if facet_tags is None or cell_tags is None:
        raise RuntimeError("Gmsh 导入未提供物理边界/单元标签")
    if comm.rank == 0:
        print(f"网格已导出：{mesh_path}", flush=True)

    continue_input = None
    if comm.rank == 0:
        while True:
            answer = input("网格已保存，是否继续仿真？(y/n) [n]: ").strip().lower()
            if answer in ("y", "yes"):
                continue_input = True
                break
            if answer in ("", "n", "no"):
                continue_input = False
                break
            print("请输入 y 或 n。")
    continue_simulation = comm.bcast(continue_input, root=0)
    if not continue_simulation:
        if comm.rank == 0:
            print("已选择仅导出网格，仿真未启动。", flush=True)
        return

    young_modulus = float(parameters["young_modulus_mpa"])
    poisson_ratio = float(parameters["poisson_ratio"])
    ratio = float(parameters["c01_c10_ratio"])
    shear_modulus = young_modulus / (2.0 * (1.0 + poisson_ratio))
    c_sum = shear_modulus / 2.0
    c10 = c_sum / (1.0 + ratio)
    c01 = ratio * c10
    bulk_modulus = young_modulus / (3.0 * (1.0 - 2.0 * poisson_ratio))
    if comm.rank == 0:
        print(
            f"Mooney-Rivlin 参数：C10={c10:.8g} MPa, C01={c01:.8g} MPa, "
            f"K={bulk_modulus:.8g} MPa"
        )

    hex_cell = basix.CellType.tetrahedron
    displacement_element = basix.ufl.element(
        "Lagrange", hex_cell, 2, shape=(3,)
    )
    pressure_element = basix.ufl.element("DG", hex_cell, 0)
    log_volume_element = basix.ufl.element("Lagrange", hex_cell, 1)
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
    bcs = [bottom_bc]

    identity = ufl.Identity(3)
    deformation_gradient = ufl.variable(identity + ufl.grad(displacement))
    right_cauchy_green = deformation_gradient.T * deformation_gradient
    jacobian = ufl.det(deformation_gradient)
    log_jacobian = ufl.ln(jacobian)
    invariant_1 = ufl.tr(right_cauchy_green)
    invariant_2 = 0.5 * (
        invariant_1**2 - ufl.tr(right_cauchy_green * right_cauchy_green)
    )
    isochoric_energy = (
        c10 * (jacobian ** (-2.0 / 3.0) * invariant_1 - 3.0)
        + c01 * (jacobian ** (-4.0 / 3.0) * invariant_2 - 3.0)
    )
    mixed_energy = (
        isochoric_energy
        + pressure * (log_jacobian - log_volume_strain)
        + (bulk_modulus / 2.0) * log_volume_strain**2
    )

    dx = ufl.Measure("dx", domain=domain, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=domain, subdomain_data=facet_tags)
    pressure_load = fem.Constant(domain, PETSc.ScalarType(0.0))
    current_area_vector = (
        jacobian
        * ufl.inv(deformation_gradient).T
        * ufl.FacetNormal(domain)
    )
    test_displacement, _, _ = ufl.TestFunctions(W)
    residual = ufl.derivative(
        mixed_energy * dx(TAG_SOLID), state, ufl.TestFunction(W)
    ) + pressure_load * ufl.dot(
        test_displacement, current_area_vector
    ) * ds(TAG_TOP)
    jacobian_form = ufl.derivative(residual, state, ufl.TrialFunction(W))

    problem = NonlinearProblem(
        residual,
        state,
        bcs=bcs,
        J=jacobian_form,
        petsc_options_prefix="mooney_rivlin_pressure_",
        petsc_options={
            "snes_type": "newtonls",
            "snes_linesearch_type": "bt",
            "snes_rtol": 1e-8,
            "snes_atol": 1e-9,
            "snes_max_it": 30,
            "ksp_type": "preonly",
            "pc_type": "lu",
            "pc_factor_mat_solver_type": "mumps",
        },
    )

    def report_newton_iteration(
        _snes: PETSc.SNES, iteration: int, residual_norm: float
    ) -> None:
        if comm.rank == 0:
            print(
                f"  Newton 迭代 {iteration}: 残差范数={residual_norm:.6e}",
                flush=True,
            )

    problem.solver.setMonitor(report_newton_iteration)

    top_reference_area_form = fem.form(1.0 * ds(TAG_TOP))
    top_reference_area = comm.allreduce(
        fem.assemble_scalar(top_reference_area_form), op=MPI.SUM
    )
    if top_reference_area <= 0.0:
        raise RuntimeError("顶部参考面积无效")
    average_compression_form = fem.form(-displacement[2] * ds(TAG_TOP))
    current_projected_area_form = fem.form(
        current_area_vector[2] * ds(TAG_TOP)
    )

    result_name = (
        f"mooney_rivlin_{geometry_name(parameters)}"
        f"_h{safe_number(float(parameters['height_mm']))}"
        f"_E{safe_number(young_modulus)}_nu{safe_number(poisson_ratio)}"
        f"_ratio{safe_number(ratio)}"
        f"_pmax{safe_number(float(parameters['max_pressure_mpa']))}"
        f"_n{int(parameters['pressure_steps'])}"
        f"_mesh{safe_number(float(parameters['mesh_size_mm']))}mm"
        f"_{parameters['run_id']}"
    )
    xdmf_path = output_dir / f"{result_name}.xdmf"
    csv_path = output_dir / f"{result_name}.csv"
    if comm.rank == 0:
        csv_file = csv_path.open("w", newline="", encoding="utf-8")
        csv_writer = csv.writer(csv_file)
        csv_writer.writerow(
            [
                "step",
                "pressure_MPa",
                "top_average_compression_mm",
                "applied_vertical_force_N",
                "C10_MPa",
                "C01_MPa",
                "E_MPa",
                "poisson_ratio",
                "C01_over_C10",
                "newton_iterations",
                "snes_reason",
            ]
        )
    else:
        csv_file = None
        csv_writer = None

    first_piola = ufl.diff(
        isochoric_energy + pressure * log_jacobian, deformation_gradient
    )
    cauchy_stress = first_piola * deformation_gradient.T / jacobian
    deviatoric_stress = ufl.dev(cauchy_stress)
    von_mises = ufl.sqrt(
        1.5 * ufl.inner(deviatoric_stress, deviatoric_stress)
    )
    output_displacement_space = fem.functionspace(
        domain, ("Lagrange", 1, (3,))
    )
    output_scalar_space = fem.functionspace(domain, ("Lagrange", 1))
    stress_space = output_scalar_space
    von_mises_out = fem.Function(stress_space, name="von_mises_stress_MPa")
    von_mises_expression = fem.Expression(
        von_mises, stress_space.element.interpolation_points
    )

    pressure_steps = int(parameters["pressure_steps"])
    max_pressure = float(parameters["max_pressure_mpa"])
    with io.XDMFFile(comm, str(xdmf_path), "w") as xdmf:
        xdmf.write_mesh(domain)
        xdmf.write_meshtags(cell_tags, domain.geometry)
        for step in range(1, pressure_steps + 1):
            current_pressure = max_pressure * step / pressure_steps
            pressure_load.value = PETSc.ScalarType(current_pressure)
            if comm.rank == 0:
                print(
                    f"压力步 {step}/{pressure_steps}: "
                    f"目标压力={current_pressure:.6g} MPa，开始解算。",
                    flush=True,
                )
            problem.solve()
            state.x.scatter_forward()
            reason = problem.solver.getConvergedReason()
            iterations = problem.solver.getIterationNumber()
            if reason <= 0:
                raise RuntimeError(
                    f"压力步 {step}/{pressure_steps} 求解未收敛："
                    f"SNES reason={reason}，迭代={iterations}"
                )

            local_compression = fem.assemble_scalar(average_compression_form)
            average_compression = comm.allreduce(local_compression, op=MPI.SUM)
            local_projected_area = fem.assemble_scalar(
                current_projected_area_form
            )
            projected_area = comm.allreduce(local_projected_area, op=MPI.SUM)
            applied_force = current_pressure * projected_area

            if comm.rank == 0 and csv_writer is not None:
                csv_writer.writerow(
                    [
                        step,
                        f"{current_pressure:.8g}",
                        f"{average_compression / top_reference_area:.8g}",
                        f"{applied_force:.8g}",
                        f"{c10:.8g}",
                        f"{c01:.8g}",
                        f"{young_modulus:.8g}",
                        f"{poisson_ratio:.8g}",
                        f"{ratio:.8g}",
                        iterations,
                        reason,
                    ]
                )
                csv_file.flush()

            displacement_out = fem.Function(
                output_displacement_space, name="displacement"
            )
            displacement_out.interpolate(state.sub(0).collapse())
            pressure_out = fem.Function(
                output_scalar_space, name="hydrostatic_pressure_MPa"
            )
            pressure_out.interpolate(state.sub(1).collapse())
            log_volume_out = state.sub(2).collapse()
            log_volume_out.name = "log_volume_strain"
            von_mises_out.interpolate(von_mises_expression)
            von_mises_out.x.scatter_forward()
            xdmf.write_function(displacement_out, current_pressure)
            xdmf.write_function(pressure_out, current_pressure)
            xdmf.write_function(log_volume_out, current_pressure)
            xdmf.write_function(von_mises_out, current_pressure)
            if comm.rank == 0:
                print(
                    f"步 {step}/{pressure_steps}: p={current_pressure:.6g} MPa, "
                    f"平均压缩={average_compression / top_reference_area:.6g} mm, "
                    f"力={applied_force:.6g} N, Newton={iterations}",
                    flush=True,
                )

    if csv_file is not None:
        csv_file.close()
    if comm.rank == 0:
        print(f"ParaView 场结果：{xdmf_path}")
        print(f"力-位移 CSV：{csv_path}")


if __name__ == "__main__":
    main()