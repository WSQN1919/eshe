# 力-位移模拟：环境与移植指南

这份指南写给第一次接触 Python 环境的同学，并假设接收方也使用 WSL。按顺序
完成后，就可以在 WSL 里打开项目、创建所需环境并运行模拟。一般不需要自己
单独安装或配置 FEniCSx、Gmsh、PETSc 和 MPI。

版本记录日期：2026-11-30。版本来自本项目实际运行的 `eshe-fenics` Conda
环境。注意：当前电脑的 `base` 环境使用 Python 3.14.8，但模拟实际使用的是
独立的 `eshe-fenics` 环境和 Python 3.12.16。

## 1. 当前项目环境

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

[`environment.yml`](environment.yml) 是环境安装说明书：它指定 Python、
DOLFINx 和 Gmsh 的版本，Conda 会自动安装所需的其他数学和并行计算依赖。
它不包含已经安装好的环境本身，也不是锁定每一个底层文件的完整快照。

## 2. 先弄清楚：哪些要安装，哪些不用

- **GitHub 传递的是项目文件**，例如 Python 脚本、说明文档、CSV 数据和环境
  清单。GitHub 不会把发送方电脑里已经安装的 Conda 环境复制给接收方。
- 接收方需要在自己的电脑上安装 Conda，再根据 `environment.yml` 创建一个
  独立环境。正常情况下不需要手动安装 PETSc、MPI、Gmsh 或 FEniCSx。
- 如果只想查看已有的力-位移曲线，拿到对应的 CSV 文件即可，不需要安装
  Python、Conda、Gmsh 或 FEniCSx。
- 如果要重新运行模拟，才需要完整环境。若要在 ParaView 中查看网格/场结果，
  `.xdmf` 文件和同名配套的 `.h5` 文件必须放在一起。

建议通过 GitHub 仓库传递两个脚本、`README.md`、本指南、`environment.yml`
以及需要的结果文件。不要把安装好的 Conda 环境目录复制到仓库。仓库里的
VS Code 设置也不包含某台电脑专用的解释器路径；接收方需要在 VS Code 中
选择自己新建的环境。

## 3. 接收方按步骤安装和运行

以下步骤假设接收方已经安装 WSL2 和 Ubuntu。项目是在 Linux/WSL2 上验证的；
请全程在 **Ubuntu/WSL 终端**中执行命令，不要在 PowerShell 或 Windows 的
Python 终端中执行。这样 Python、Conda、Gmsh 和 FEniCSx 都会安装在同一个
Linux 环境里。

### 第 3.1 步：打开并确认 Ubuntu/WSL

在 Windows 开始菜单打开 **Ubuntu**（或接收方日常使用的 WSL Linux
发行版），然后在打开的终端执行：

```bash
uname -a
pwd
```

`uname` 输出应包含 `Linux`；`pwd` 通常显示类似 `/home/你的用户名` 的
Linux 路径。项目建议放在 WSL 自己的 Linux 家目录里，例如 `~/projects`，
不要放在 `/mnt/c/...` 下面运行，以免遇到路径和性能问题。如果 Ubuntu 尚未
安装，请联系发送方或学校 IT 帮忙准备好 WSL2 和 Ubuntu，再继续本指南。

接下来需要用到下载、解压和获取代码的工具。在 Ubuntu/WSL 终端运行：

```bash
sudo apt update
sudo apt install -y curl git unzip
```

输入 WSL 用户密码时屏幕不会显示字符，这是正常的；输入完成后按回车。

### 第 3.2 步：取得项目文件

先确认你能访问发送方提供的 GitHub 仓库（私有仓库需要仓库所有者先邀请你）。
以下两种方式任选一种：

**方式 A：网页下载（不需要 Git）**

1. 在浏览器打开 GitHub 仓库页面。
2. 点击绿色 **Code** 按钮，再点击 **Download ZIP**。
3. 在 Ubuntu/WSL 终端建立项目目录：

   ```bash
   mkdir -p ~/projects
   ```

4. 在 Windows 文件管理器地址栏输入 `\\wsl$`，打开对应的 Ubuntu 文件系统，
   进入 `home/你的Linux用户名/projects`，把刚下载的 ZIP 复制进去。
5. 回到 Ubuntu/WSL 终端，解压 ZIP（把 `文件名.zip` 换成实际文件名）：

   ```bash
   unzip ~/projects/文件名.zip -d ~/projects
   ```

6. 用 `ls ~/projects` 查看解压出来的文件夹名称，再 `cd` 进入该文件夹。确认
   执行 `ls` 后能看到 `try_cell` 文件夹。

**方式 B：使用 Git 命令**

在 Ubuntu/WSL 终端执行。把示例地址替换为发送方给你的仓库地址：

```bash
mkdir -p ~/projects
cd ~/projects
git clone https://github.com/用户名/仓库名.git eshe
cd eshe
```

进入项目根目录后，下面这个命令应该列出 `try_cell` 文件夹：

```bash
ls
```

> **重要：**之后创建环境的命令需要在项目根目录执行，也就是能看到
> `try_cell` 文件夹的那个目录。

### 第 3.3 步：安装 Miniforge（只需安装一次）

Miniforge 是一个包含 Conda 的 Python 环境管理工具。请在 Ubuntu/WSL 终端
中执行以下命令，下载并启动适用于当前项目 `x86_64` 平台的安装程序：

```bash
cd ~
curl -L -O https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh
```

安装程序会在终端中提出问题：阅读许可后输入 `yes` 接受；安装位置通常直接
按回车使用默认值；如果询问是否初始化 Conda，输入 `yes`。安装完成后关闭并
重新打开 Ubuntu 终端，然后检查：

```bash
conda --version
```

如果显示类似 `conda 26.x.x` 的版本号，说明安装成功。如果显示
`conda: command not found`，先关闭并重新打开终端；仍不行时执行
`source ~/.bashrc` 后再试。

### 第 3.4 步：用项目清单创建环境

先在 Ubuntu 终端进入项目根目录。若用上面的 Git 示例克隆，执行：

```bash
cd ~/projects/eshe
```

若项目放在其他位置，请把路径换成实际位置。确认文件存在：

```bash
ls try_cell/environment.yml
```

然后创建环境：

```bash
conda env create -f try_cell/environment.yml
```

Conda 会从网络下载 Python、FEniCSx 和相关依赖，可能需要几分钟。完成后
激活环境：

```bash
conda activate eshe-fenics
```

命令提示符前面出现 `(eshe-fenics)` 就表示环境已激活。每次新开终端要运行
项目时，都需要先进入项目目录并重新执行 `conda activate eshe-fenics`。

### 第 3.5 步：检查是否用对环境

在已激活环境的终端执行：

```bash
python --version
python -c "import dolfinx, gmsh; print('DOLFINx', dolfinx.__version__, 'Gmsh', gmsh.__version__)"
```

Python 应显示 3.12.x；第二条命令应显示 DOLFINx `0.11.0` 和 Gmsh
`4.15.2`。如果 Python 显示其他版本，先执行
`conda activate eshe-fenics`，再检查一次。

### 第 3.6 步：运行模拟

保持 `(eshe-fenics)` 环境已激活，并在项目根目录执行：

```bash
python try_cell/run_tet.py
```

运行混合六面体模型则执行：

```bash
python try_cell/run_mixed_hex.py
```

计算需要一些时间。新结果会写入 `try_cell/results/`。已有结果文件不会因为
创建环境而自动重新生成。若只查看曲线，可直接打开对应的 CSV；若使用
ParaView，打开 `.xdmf` 并确保相应 `.h5` 文件也在同一目录。

### 第 3.7 步（可选）：在 VS Code 中打开

1. 在 Windows 安装 VS Code，并安装 **WSL** 和 **Python** 扩展。
2. 在 Ubuntu/WSL 终端进入项目根目录，输入 `code .`。这会打开连接到 WSL
   的 VS Code 窗口。
3. 确认 VS Code 左下角显示 WSL/Ubuntu。如果提示在 WSL 中安装扩展，选择安装；
   不要选 Windows 本机的 Python。
4. 在 VS Code 按 `Ctrl+Shift+P`，输入并选择 **Python: Select Interpreter**。
5. 选择名称包含 `eshe-fenics` 的 Python 解释器。

如果列表中没有它，先在 Ubuntu 终端执行 `conda activate eshe-fenics`，确认
上一步的 Python 检查成功，再重新打开 VS Code 窗口。

## 4. 常见问题

| 现象 | 处理办法 |
|---|---|
| `conda: command not found` | 重新打开 Ubuntu 终端；或执行 `source ~/.bashrc`。确认你在 Ubuntu/WSL 终端，而不是 PowerShell。 |
| `environment.yml` 找不到 | 用 `cd` 进入项目根目录；运行 `ls try_cell/environment.yml` 检查路径。 |
| `CondaValueError` 提示环境已存在 | 先运行 `conda activate eshe-fenics`；如果是旧环境且不再需要，可先阅读下一节的重建说明。 |
| `No module named dolfinx` 或 `No module named gmsh` | 通常是没有激活正确环境。运行 `conda activate eshe-fenics`，再执行版本检查命令。 |
| 下载或创建环境失败 | 检查网络连接后重试。首次安装会下载较多科学计算依赖；不要在下载未完成时关闭终端。 |
| MPI/PETSc 相关错误 | 确认命令是在 Ubuntu/WSL 终端运行，而不是 Windows 原生 Python 或 PowerShell；并确认 `conda activate eshe-fenics` 已成功。 |

如果环境安装中断，通常可以重新执行创建命令。若提示同名环境已经存在、但
环境不可用，可以先确认没有重要内容，再删除并重建该**专用环境**：

```bash
conda env remove -n eshe-fenics
conda env create -f try_cell/environment.yml
```

不要把 `base` 环境删掉。

## 5. 给发送方的移植建议

一般个人或小团队使用时，最简单的办法是把代码、所需数据/结果和
`environment.yml` 一起放到 GitHub，再把仓库链接发给接收方。结果文件目前
体积较小，可以直接放在仓库中；如果今后 HDF5 文件变大，再考虑 Git LFS。

本项目已在 Linux/WSL2 上验证。若需要许多接收方都获得几乎完全一致的系统
环境，可以再制作 Docker/Dev Container；这比维护 `environment.yml` 多一些
配置工作，初次移植通常不必做。
