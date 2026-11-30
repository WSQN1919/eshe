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

建议把两个脚本、`README.md`、本指南、`environment.yml` 以及需要的结果文件
放在同一个 GitHub 仓库中，再让每位队友用 Git 克隆。不要把安装好的 Conda
环境目录复制到仓库。仓库里的 VS Code 设置也不包含某台电脑专用的解释器
路径；接收方需要在 VS Code 中选择自己新建的环境。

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

接下来需要用到下载和获取代码的工具。在 Ubuntu/WSL 终端运行：

```bash
sudo apt update
sudo apt install -y curl git
```

输入 WSL 用户密码时屏幕不会显示字符，这是正常的；输入完成后按回车。

### 第 3.2 步：取得项目文件

推荐使用 Git 克隆，这样以后可以方便地和 GitHub 同步修改。

1. 在浏览器打开发送方给你的 GitHub 仓库页面。
2. 如果仓库是私有的，先接受仓库所有者发来的邀请；没有权限时请先联系发送方。
3. 点击绿色 **Code** 按钮，选择 **HTTPS**，点击复制按钮复制仓库地址。地址
   一般长这样：`https://github.com/账号名/仓库名.git`。
4. 回到 Ubuntu/WSL 终端，先建立项目目录并进入：

   ```bash
   mkdir -p ~/projects
   cd ~/projects
   ```

5. 输入 `git clone `（注意末尾有一个空格），把刚才复制的 HTTPS 地址粘贴
   到命令后面，再输入空格和 `eshe`，最后按回车。整条命令的格式如下：

   ```text
   git clone https://github.com/账号名/仓库名.git eshe
   ```

   上面是格式示例，不要原样输入“账号名/仓库名”；要粘贴你自己的完整仓库
   地址。`eshe` 是本地文件夹名字，可以保留不变。

6. 等待克隆完成，再进入刚创建的项目文件夹：

   ```bash
   cd eshe
   ```

公开仓库通常可以直接克隆。若仓库是私有的，GitHub 可能要求登录或授权；
确保队友已接受仓库邀请。如果仍无法登录，请联系仓库所有者帮忙设置访问权限，
不要把密码或访问令牌发在聊天消息里。克隆完成后，检查是否进入了正确的项目
文件夹：

```bash
cd ~/projects/eshe
ls
```

输出中应该能看到 `try_cell` 文件夹。这个目录就是“项目根目录”；后续按
本指南创建环境和运行脚本时，先在 WSL 终端进入这个目录。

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

先在 Ubuntu 终端进入刚克隆的项目根目录：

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
| `CondaValueError` 提示环境已存在 | 先运行 `conda activate eshe-fenics`；如果环境损坏且不再需要，可按本节下方的重建说明处理。 |
| `No module named dolfinx` 或 `No module named gmsh` | 通常是没有激活正确环境。运行 `conda activate eshe-fenics`，再执行版本检查命令。 |
| 下载或创建环境失败 | 检查网络连接后重试。首次安装会下载较多科学计算依赖；不要在下载未完成时关闭终端。 |
| MPI/PETSc 相关错误 | 确认命令是在 Ubuntu/WSL 终端运行，而不是 Windows 原生 Python 或 PowerShell；并确认 `conda activate eshe-fenics` 已成功。 |
| `Author identity unknown` | 首次提交前设置 Git 提交者信息：运行 `git config --global user.name "你的名字"` 和 `git config --global user.email "你的GitHub邮箱"`。这是提交署名，不是密码。 |

如果环境安装中断，通常可以重新执行创建命令。若提示同名环境已经存在、但
环境不可用，可以先确认没有重要内容，再删除并重建该**专用环境**：

```bash
conda env remove -n eshe-fenics
conda env create -f try_cell/environment.yml
```

不要把 `base` 环境删掉。

## 5. 怎样通知队友并保持同步

### 发出邀请和仓库地址

1. 先确认项目已经上传到 GitHub。打开仓库网页，确认能看到 `try_cell` 文件夹、
   `environment.yml`、两个运行脚本和本指南。
2. 在仓库网页点击绿色 **Code** → **HTTPS** → 复制仓库地址。
3. 如果仓库是私有的，仓库所有者需要在仓库的 **Settings → Collaborators**
   （或 **Manage access**）里添加队友的 GitHub 用户名。队友要接受 GitHub
   发出的邀请才能克隆。若找不到该设置，请让仓库所有者或老师帮忙。
4. 把下面的通知模板发给队友，并将方括号中的内容换成真实信息。

### 可以直接发给队友的消息

> 大家好，我把力-位移模拟项目放到了 GitHub：**[粘贴仓库 HTTPS 地址]**。
> 请在 Ubuntu/WSL 终端中按顺序操作，不要在 PowerShell 里运行 Linux 命令：
>
> 1. 如果还没有 Git，先按项目指南第 3.1 步安装。
> 2. 打开仓库链接；如果是私有仓库，请先接受我发出的 GitHub 邀请。
> 3. 按指南第 3.2 步克隆项目，然后继续完成 Miniforge 和 Conda 环境安装。
> 4. 项目环境和运行步骤见仓库中的
>    `try_cell/ENVIRONMENT_AND_TRANSFER.md`。
>
> 之后每次开始工作前，在项目目录运行 `git pull` 获取队友的更新。完成修改
> 后用 `git add`、`git commit`、`git push` 上传。请只克隆一次，之后一直在
> 同一个项目文件夹工作。

### 日常同步：先拉取，再提交和推送

GitHub 是大家共同的“中转站”，但每个人的 WSL 里都有自己独立的一份项目。
修改不会自动出现在队友电脑上，需要通过 GitHub 交换：

**开始工作前：**在 Ubuntu/WSL 终端进入项目目录，拉取队友已经上传的修改：

```bash
cd ~/projects/eshe
git pull
```

**完成修改后：**先查看改了哪些文件，再提交并上传：

```bash
git status
git add try_cell/run_tet.py
git commit -m "Describe your change"
git push
```

把 `try_cell/run_tet.py` 换成你实际修改的文件路径。若修改了多个文件，可以
逐个 `git add 文件路径`；`git add .` 会把当前项目里的所有修改都加入本次
提交，初学时建议先用 `git status` 检查清楚再执行。

简单来说：

- `git pull`：把 GitHub 上队友已提交的修改取到自己的项目里。
- `git add` 和 `git commit`：选择并记录自己的修改，提交还只保存在本机。
- `git push`：把本机已提交的修改上传到 GitHub，队友之后就能 `git pull`。

如果 `git push` 提示没有权限，联系仓库所有者授予写权限；如果多人同时修改
同一文件而出现冲突，先不要删除或覆盖文件，把提示信息发给队友一起处理。

同步的是代码、文档和提交到仓库的数据文件，不是已经安装好的 Conda 环境。
如果 `environment.yml` 有更新，先 `git pull`，再更新自己 WSL 里的环境：

```bash
conda env update -n eshe-fenics -f try_cell/environment.yml
```

本项目已在 Linux/WSL2 上验证。结果文件目前体积较小，可以随 GitHub 仓库
传递；如果今后 HDF5 文件变大，再考虑 Git LFS。
