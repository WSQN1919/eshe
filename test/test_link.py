import numpy as np
# 导入 NumPy 数值计算库并命名为 np；本程序没有直接使用它。
from mpi4py import MPI
# 导入 MPI 并行通信接口；通过 MPI 可以获得多个进程共同使用的通信器。
import ufl
# 导入 UFL，以便用变量、梯度和积分表示偏微分方程的弱形式。
from dolfinx import fem, mesh, io
# 从 DOLFINx 导入有限元计算、网格和输入输出相关模块；其中 mesh 在本文件中未直接使用。
from dolfinx.fem.petsc import LinearProblem
# 导入能够把弱形式组装成线性方程组并调用 PETSc 求解器的 LinearProblem 类。
import gmsh
# 导入 Gmsh 函数库，用于建立几何模型、划分网格并标记几何区域。
from dolfinx.io import gmsh as gmshio  # 新版导入路径
# 从 DOLFINx 导入 gmsh 子模块，并使用 gmshio 简称调用 Gmsh 模型与 DOLFINx 网格之间的转换函数。

# ================= 1. 使用 Gmsh 建模 =================
# 以下注释所在区块使用 Gmsh 建立矩形几何并划分二维网格。
gmsh.initialize()
# 启动 Gmsh 程序运行所需的内部状态，使后续 Gmsh 函数可以正常执行。
gmsh.model.add("test_model")
# 在 Gmsh 中创建一个名为 test_model 的几何模型，并把它设为当前模型。

# 创建一个 1x1 的矩形
# 一角位于坐标原点，另一角位于 (1, 1)，边长分别为 1 的矩形平面。
gmsh.model.occ.addRectangle(0, 0, 0, 1, 1)
# 调用 OpenCASCADE 几何接口创建矩形：前两个参数为左下角坐标 (0, 0, 0)，后两个参数为宽度 1 和高度 1。
gmsh.model.occ.synchronize()
# 把刚才对几何内核 OCC 做出的创建操作同步到 Gmsh 当前模型，以便生成网格时能够读取这些几何实体。

# 标记物理组（非常重要，FEniCSx 需要知道网格边界）
# 物理组把几何对象编为指定编号，转换网格后可以通过标签找到面和边界。
gmsh.model.add_physical_group(2, [1], tag=1)  # 标记整个面
# 创建维度为 2 的物理组：将 Gmsh 实体编号 1 的二维面标记为标签 1。
gmsh.model.add_physical_group(1, [1, 2, 3, 4], tag=2)  # 标记四条边界线
# 创建维度为 1 的物理组：将编号 1 到 4 的四条线标记为标签 2。

# 生成 2D 网格
# Gmsh 将矩形几何离散成由二维三角形或四边形组成的网格。
gmsh.model.mesh.generate(2)
# 生成维度为 2 的网格；参数 2 表示网格最高维度是二维。

# 将 Gmsh 模型转换为 FEniCSx 网格（DOLFINx 0.11 需要指定根进程和几何维度）
# 该转换同时返回计算网格以及各个几何实体对应的标签。
mesh_data = gmshio.model_to_mesh(gmsh.model, MPI.COMM_WORLD, rank=0, gdim=2)
# 将当前 Gmsh 模型转换为 DOLFINx 网格：使用 MPI 的全部进程通信器，由编号为 0 的进程负责读取根数据，并指定几何维度为二维。
domain = mesh_data.mesh
# 从转换结果中取出实际的 DOLFINx 网格对象，并保存到 domain。
cell_tags = mesh_data.cell_tags
# 从转换结果中取出二维网格单元（面）的标签对象，并保存到 cell_tags；本程序未进一步使用它。
facet_tags = mesh_data.facet_tags
# 从转换结果中取出一维网格边界（线）的标签对象，并保存到 facet_tags。
gmsh.finalize()
# 关闭 Gmsh 已初始化的运行状态并释放相关资源；网格数据已经复制或转换到 mesh_data 中。

# ================= 2. 使用 FEniCSx 求解 =================
# 以下区块在转换得到的网格上定义有限元函数空间、方程和边界条件，并进行求解。
# 定义一次拉格朗日有限元空间
# 一次拉格朗日元只使用三角形顶点上的函数值作为未知量，每个单元上的函数是一次多项式。
V = fem.functionspace(domain, ("Lagrange", 1))
# 在 domain 上建立一次拉格朗日有限元函数空间 V；第一个参数指定网格，第二个参数指定有限元类型和次数。

# 设置边界条件（边界值为 0）
# Dirichlet 边界条件要求标签为 2 的边界上的解等于零。
u0 = fem.Function(V)
# 在有限元空间 V 中创建一个函数 u0；它的每个自由度都有一个数值，初始值由底层存储决定。
u0.x.array[:] = 0.0
# 取出 u0 的全部自由度数组，并把所有元素赋为零，使边界函数整体值为零。
bdofs = fem.locate_dofs_topological(V, domain.topology.dim - 1, facet_tags.find(2))
# 找出属于标签 2 的边界线上的 V 自由度：第一个参数是函数空间，第二个参数是边界的拓扑维度，第三个参数返回标签为 2 的边编号。
bc = fem.dirichletbc(u0, bdofs)
# 创建 Dirichlet 边界条件对象，规定 bdofs 对应的自由度必须等于 u0 中的值，即零。

# 定义泊松方程的弱形式：-nabla^2(u) = f
# 本段把方程乘以测试函数并在区域上积分，得到可以直接组装为线性方程组的形式。
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
# u 是待求的试函数，v 是测试函数；二者都属于有限元空间 V。
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
# 定义双线性形式 a：grad(u) 与 grad(v) 的点积在整个区域积分；其中 dx 表示对区域单元积分，组装后形成刚度矩阵。
f = fem.Constant(domain, 10.0)  # 内部热源 f = 10
# 在 domain 上定义常量系数 f，其数值为 10，表示方程右端在区域内部处处为该常数。
L = f * v * ufl.dx
# 定义线性形式 L：右端源项 f 与测试函数 v 相乘，并在整个区域积分，组装后形成右端向量。

# 求解线性方程组
# LinearProblem 根据双线性形式、线性形式和边界条件组装并求解 PETSc 线性系统。
problem = LinearProblem(a, L, bcs=[bc], petsc_options_prefix="poisson")
# 创建线性问题：用 a 作为左端矩阵形式，用 L 作为右端向量形式，bc 为边界条件，并给 PETSc 求解器选项使用前缀 poisson。
uh = problem.solve()
# 求解线性方程组，并把得到的有限元解保存到变量 uh 中。

# ================= 3. 导出结果供 ParaView 查看 =================
# 以下区块把网格和计算解写成 ParaView 能读取的 XDMF/HDF5 文件格式。
output_file = "./test/fenicsx_result.xdmf"
# 定义相对路径格式的输出文件名；运行时工作目录是仓库时，文件会写入 test 子目录。
with io.XDMFFile(domain.comm, output_file, "w") as f:
# 创建 XDMF 输出文件：domain.comm 是 MPI 通信器，第二个参数是文件名，第三个参数 "w" 表示覆盖写入；with 块结束时自动关闭文件。
    f.write_mesh(domain)
# 将计算所使用的 domain 网格写入 XDMF 文件。
    f.write_function(uh)
# 将有限元解 uh 的数值写入同一个结果文件；使用默认时间值。

print(f"✅ 计算完成！结果已保存为 {output_file}")
# 输出提示文本：Python 会先把 output_file 的字符串内容代入花括号，再把完整提示打印到终端。