"""Interactive configuration and magnetic-field matrix demo."""

import re
import time

import numpy as np
import matplotlib.pyplot as plt

import matrix as builder


def prompt_float(prompt, default):
    while True:
        response = input("{} [{:.4g}]: ".format(prompt, default)).strip()
        if not response:
            return default
        try:
            value = float(response)
        except ValueError:
            print("请输入有效数字。")
            continue
        if np.isfinite(value):
            return value
        print("数值必须为有限值。")


def prompt_positive_float(prompt, default):
    while True:
        value = prompt_float(prompt, default)
        if value > 0:
            return value
        print("数值必须大于 0。")


def prompt_nonnegative_float(prompt, default):
    while True:
        value = prompt_float(prompt, default)
        if value >= 0:
            return value
        print("数值必须大于或等于 0。")


def prompt_integer(prompt, default, minimum=1, maximum=None, odd=False):
    while True:
        response = input("{} [{}]: ".format(prompt, default)).strip()
        if not response:
            value = default
        else:
            try:
                value = int(response)
            except ValueError:
                print("请输入有效整数。")
                continue
        if value < minimum:
            print("数值不能小于 {}。".format(minimum))
            continue
        if maximum is not None and value > maximum:
            print("数值不能大于 {}。".format(maximum))
            continue
        if odd and value % 2 == 0:
            print("请输入奇数，以保留中心位置。")
            continue
        return value


def prompt_orientation(prompt, default=(0, 0, 1)):
    default_text = ",".join(str(value) for value in default)
    while True:
        response = input("{} [{}]: ".format(prompt, default_text)).strip()
        if not response:
            return tuple(default)
        parts = response.replace("，", " ").replace(",", " ").replace(";", " ").split()
        if len(parts) != 3:
            print("朝向需要三个数字，例如 0,0,1 或 0 0 -1。")
            continue
        try:
            orientation = tuple(float(part) for part in parts)
        except ValueError:
            print("朝向需要三个有效数字。")
            continue
        norm_squared = sum(value * value for value in orientation)
        if not np.isfinite(norm_squared) or norm_squared <= 1e-12:
            print("朝向不能为零向量，且分量必须为有限值。")
            continue
        return orientation


def prompt_type_names(label, default="standard"):
    while True:
        response = input(
            "{}类型名称（逗号分隔）[{}]: ".format(label, default)
        ).strip()
        names = [
            name.strip()
            for name in response.replace("，", ",").split(",")
        ]
        if not response:
            return [default]
        if all(names) and len(set(names)) == len(names):
            return names
        print("类型名称不能为空且不能重复。")


def prompt_magnet_types():
    types = {}
    for name in prompt_type_names("磁铁"):
        print("配置磁铁类型：{}".format(name))
        types[name] = {
            "a": prompt_positive_float("半径 / mm", 3.0),
            "H": prompt_positive_float("高度 / mm", 1.0),
            "M": prompt_float("磁化强度 / A/m", 1e6),
            "sag": prompt_orientation("磁化方向（x,y,z）", (0, 0, 1)),
        }
    return types


def prompt_hall_types():
    types = {}
    for name in prompt_type_names("霍尔元件"):
        print("配置霍尔元件类型：{}".format(name))
        types[name] = {
            "sag": prompt_orientation("敏感方向（x,y,z）", (0, 0, 1)),
            "maxb": prompt_nonnegative_float("量程 / G", 1000.0),
        }
    return types


def parse_type_indices(response, count, allow_ranges=False, allow_all=False):
    indices = []
    tokens = re.findall(r"\([^)]*\)|\S+", response)
    for token in tokens:
        if allow_all and token.lower() == "all":
            indices.extend(range(count))
            continue
        if allow_ranges and token.startswith("("):
            match = re.fullmatch(
                r"\(\s*(-?\d+)\s*,\s*(-?\d+)\s*,\s*(-?\d+)\s*\)",
                token,
            )
            if match is None:
                raise ValueError("范围格式应为 (start,end,step)，end 不包含。")
            start, end, step = map(int, match.groups())
            if step == 0:
                raise ValueError("范围步长不能为 0。")
            selected = list(range(start, end, step))
            if not selected:
                raise ValueError("范围未选中任何编号。")
            indices.extend(selected)
            continue
        try:
            indices.append(int(token))
        except ValueError as error:
            raise ValueError(
                "请输入空格分隔的整数编号、(start,end,step) 范围或 all。"
            ) from error
    return indices


def prompt_type_assignments(
    label, count, type_names, *, allow_ranges=False, allow_all=False
):
    if count < 1:
        raise ValueError("the number of {} elements must be positive".format(label))
    if not type_names:
        raise ValueError("at least one {} type is required".format(label))

    while True:
        assignments = [None] * count
        for type_name in type_names:
            while True:
                instructions = "多个编号用空格隔开；无此类型可留空"
                if allow_ranges:
                    instructions += "；范围用 (start,end,step)，end 不包含"
                if allow_all:
                    instructions += "；all 表示全部编号"
                response = input(
                    "[{}]：输入{}编号（{}）: ".format(
                        type_name, label, instructions
                    )
                ).strip()
                if not response:
                    break
                try:
                    if allow_ranges or allow_all:
                        indices = parse_type_indices(
                            response,
                            count,
                            allow_ranges=allow_ranges,
                            allow_all=allow_all,
                        )
                    else:
                        indices = [int(value) for value in response.split()]
                except ValueError as error:
                    if allow_ranges or allow_all:
                        print(error)
                    else:
                        print("请输入以空格分隔的有效整数编号。")
                    continue
                if len(indices) != len(set(indices)):
                    print("同一类型的编号不能重复。")
                    continue
                invalid = [index for index in indices if index < 0 or index >= count]
                if invalid:
                    print(
                        "编号超出范围（有效范围：0 至 {}）：{}".format(
                            count - 1, " ".join(map(str, invalid))
                        )
                    )
                    continue
                already_assigned = [
                    index for index in indices if assignments[index] is not None
                ]
                if already_assigned:
                    print(
                        "这些编号已分配给其他类型：{}".format(
                            " ".join(map(str, already_assigned))
                        )
                    )
                    continue
                for index in indices:
                    assignments[index] = type_name
                break

        missing = [
            index for index, type_name in enumerate(assignments)
            if type_name is None
        ]
        if not missing:
            return assignments
        print(
            "以下{}编号尚未分配类型：{}。请重新遍历各类型并补齐。".format(
                label, " ".join(map(str, missing))
            )
        )


def initialize_matrix():
    """Collect configuration and initialize mhma through its three setup stages."""
    # 创建对象后，下面三个 matrix 方法调用完成初始化。
    matrix = builder.mhma()

    print("\n[1/3] 定义磁铁和霍尔元件类型")
    mag_types = prompt_magnet_types()
    hall_types = prompt_hall_types()
    # 初始化调用 1/3：定义元件类型。
    matrix.define_types(mag_types, hall_types)      #dic{"name":{"a":,"h":,"M","sag":[,,]},}

    print("\n[2/3] 设置元件数量和整体几何")
    magnet_rows = prompt_integer("磁铁阵列行数", 3)
    magnet_columns = prompt_integer("磁铁阵列列数", 3)
    magnet_x_spacing = prompt_positive_float("磁铁 X 间距 / mm", 10.0)
    magnet_y_spacing = prompt_positive_float("磁铁 Y 间距 / mm", 10.0)
    magnet_z = prompt_float("磁铁 Z 高度 / mm", 7.0)
    hall_size = prompt_integer("霍尔阵列每边个数", 7, odd=True)
    hall_x_spacing = prompt_positive_float("霍尔 X 间距 / mm", 10.0)
    hall_y_spacing = prompt_positive_float("霍尔 Y 间距 / mm", 10.0)
    hall_z = prompt_float("霍尔元件 Z 高度 / mm", 0.0)
    magnet_positions = builder.create_grid_positions(
        magnet_rows,
        magnet_columns,
        magnet_x_spacing,
        magnet_y_spacing,
        magnet_z,
    )
    hall_positions = builder.create_grid_positions(
        hall_size,
        hall_size,
        hall_x_spacing,
        hall_y_spacing,
        hall_z,
    )
    # 初始化调用 2/3：配置阵列几何。positions = list[(tuple)]
    magnet_count, hall_count = matrix.configure_geometry(
        magnet_positions,
        hall_positions,
    )
    print("已配置 {} 个磁铁、{} 个霍尔元件。".format(magnet_count, hall_count))

    print("\n[3/3] 按编号分配元件类型")
    magnet_assignments = prompt_type_assignments(
        "磁铁", magnet_count, list(mag_types)
    )
    hall_assignments = prompt_type_assignments(
        "霍尔元件",
        hall_count,
        list(hall_types),
        allow_ranges=True,
        allow_all=True,
    )
    # 初始化调用 3/3：分配元件类型。assignments[index] = type
    matrix.assign_types(magnet_assignments, hall_assignments)
    for label, assignments in (
        ("磁铁", matrix.mag_type_by_index),
        ("霍尔元件", matrix.hall_type_by_index),
    ):
        summary = "; ".join(
            "{}: {}".format(
                type_name,
                ",".join(
                    str(index)
                    for index, assigned_type in enumerate(assignments)
                    if assigned_type == type_name
                ),
            )
            for type_name in dict.fromkeys(assignments)
        )
        print("{}类型分配（类型: 编号）：{}".format(label, summary))
    return matrix, hall_size, hall_x_spacing, hall_y_spacing


def run():
    matrix, hall_size, hall_x_spacing, hall_y_spacing = initialize_matrix()
    target_index = prompt_integer(
        "演示中移动的磁铁编号（0 至 {}）".format(matrix.nm - 1),
        (matrix.nm - 1) // 2,
        maximum=matrix.nm - 1,
        minimum=0,
    )

    frames = []
    print("\n逐帧霍尔读数（G）：")
    for step in range(30):
        magnet = matrix.mags[target_index]
        magnet.mz -= 0.1
        position = [magnet.mx, magnet.my, magnet.mz]
        readings = matrix.disp(
            target_index,
            position,
            magnet.sag,
            Add=True,
        )
        frames.append((step + 1, position, readings))
        print(
            "Step {:02d}/30 | 磁铁位置 (x, y, z) / mm: "
            "({:.4g}, {:.4g}, {:.4g})".format(
                step + 1, position[0], position[1], position[2]
            )
        )
        reading_grid = np.asarray(
            [np.nan if value is None else value for value in readings],
            dtype=float,
        ).reshape(hall_size, hall_size)
        for row in reading_grid:
            print(
                "  " + " ".join(
                    "{:>10}".format(
                        "{:.4g}".format(value)
                        if np.isfinite(value)
                        else "OVER"
                    )
                    for value in row
                )
            )

    finite_values = [
        value
        for _, _, readings in frames
        for value in readings
        if value is not None and np.isfinite(value)
    ]
    if not finite_values:
        raise RuntimeError("No finite Hall readings are available")

    window = builder.HeatmapWindow(
        min(finite_values),
        max(finite_values),
        grid_size=hall_size,
        x_spacing=hall_x_spacing,
        y_spacing=hall_y_spacing,
    )
    for step, position, readings in frames:
        if not window.keep_open():
            break
        window.update(readings, step=step, position=position)
        time.sleep(1)
    plt.ioff()


if __name__ == "__main__":
    run()