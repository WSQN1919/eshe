# 力-位移模拟：环境与移植

版本记录日期：2026-11-30。版本来自本项目实际运行的 `eshe-fenics` Conda
环境；`base` 环境里的 Python 3.14.8 不是运行这些脚本所用的 Python。

## 当前环境

| 项目 | 版本/信息 |
|---|---|
| 操作系统 | Linux x86_64（WSL2） |
| Conda | 26.9.3 |
| Conda 环境名 | `eshe-fenics` |
| Python | 3.12.16 |
| DOLFINx（`fenics-dolfinx`） | 0.11.0 |
| Basix（`fenics-basix`） | 0.11.0 |
| FFCx（`fenics-ffcx`） | 0.11.0 |
| UFL（`fenics-ufl`） | 2026.1.0 |
| Gmsh Python 包 | 4.15.2（通过 pip 安装） |
| NumPy | 2.2.6 |
| SciPy | 1.14.1 |
| mpi4py | 4.1.2 |
| PETSc / petsc4py | 3.25.6 / 3.25.6 |
| MPI 实现 | MPICH 5.0.1 |

`environment.yml` 固定了 Python、DOLFINx 和 Gmsh 的版本；其余 DOLFINx
依赖由 conda-forge 根据接收方的操作系统和架构解析。因此它便于重建同一
软件栈，但不是逐个二进制包完全锁定的环境快照。

## GitHub 能做什么

GitHub 用于传递代码、文档、数据和环境定义文件，不会把发送方已安装的
Conda 环境或系统库一并带给接收方。接收方需要安装 Conda（推荐
Miniforge），再按环境清单创建自己的环境；无需手工逐个配置 PETSc、MPI
等底层依赖。

建议一并提交/传递：

- `run_tet.py`、`run_mixed_hex.py` 和 `README.md`：模拟代码及用法。
- `environment.yml`：重建 Python/FEniCSx/Gmsh 环境的依赖清单。
- 需要复现或查看的结果：CSV，以及成对的 XDMF 和 HDF5 文件。CSV 可单独
  查看力-位移曲线；ParaView 结果需要 XDMF 与对应 HDF5 文件放在一起。

不要把已安装的 Conda 环境目录复制进仓库。`.vscode/settings.json` 中的
解释器路径也不应写成本机绝对路径；接收方应在 VS Code 中选择自己创建的
`eshe-fenics` 环境。结果文件当前体积较小，可以随 GitHub 仓库传递；若今后
HDF5 文件变大，再考虑 Git LFS。

## 接收方重建环境（推荐）

在 Linux 或 WSL2 终端，从仓库根目录执行：

```bash
conda env create -f try_cell/environment.yml
conda activate eshe-fenics
python -c "import dolfinx, gmsh; print('DOLFINx', dolfinx.__version__, 'Gmsh', gmsh.__version__)"
python try_cell/run_tet.py
```

运行混合六面体模型时执行：

```bash
python try_cell/run_mixed_hex.py
```

两个脚本会把输出写入 `try_cell/results/`。在 VS Code 中，将 Python
解释器切换到新建的 `eshe-fenics` 环境即可。

本项目已在 Linux/WSL2 上验证；若接收方使用 Windows，建议用 WSL2 或 Linux
容器，而不是尝试在原生 Windows 中手工拼装 MPI/PETSc/FEniCSx 依赖。若要让
多个接收方获得更一致、开箱即用的环境，可进一步把这份环境定义封装进
Docker/Dev Container；单人或小团队移植时，提交 `environment.yml` 通常最
简单。

如果接收方只需要查看已有力-位移曲线，直接提供对应 CSV 即可，无需安装
Conda、Gmsh 或 FEniCSx；只有要重新生成模拟结果时才需要完整环境。
