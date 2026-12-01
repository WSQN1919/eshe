import magpylib as magpy
import numpy as np

# ============ 磁铁固定参数 ============
R = 2.0   # 半径 (mm)
H = 2.0   # 高度 (mm)

def build_magnet(magnetization_mT):
    """创建轴向磁化的圆柱磁铁，几何中心在原点，轴线沿 Z"""
    return magpy.magnet.Cylinder(
        magnetization=(0, 0, magnetization_mT),  # 单位 mT
        dimension=(2 * R, H),                    # (直径, 高度) mm
    )

def field_at(z_mm, magnetization_mT):
    """返回轴线上 z 处的 B 向量 (mT)"""
    magnet = build_magnet(magnetization_mT)
    return magnet.getB((0, 0, z_mm))

# ============ 交互式主循环 ============
print("=== 圆柱磁铁轴向场仿真 (R=2mm, H=2mm) ===")
print("磁铁中心在 z=0，上下表面分别在 z=-1 和 z=+1")
print("轴向磁化：轴线上 Bx=By=0，读数即 Bz\n")

M_default = 1200.0  # 默认磁化强度 1200 mT = 1.2 T (NdFeB)

while True:
    # 1. 输入磁化强度（直接回车用默认值）
    s = input(f"磁化强度 (mT) [默认 {M_default}]: ").strip()
    M = float(s) if s else M_default

    # 2. 输入检测点轴向坐标
    s = input("检测点轴向坐标 z (mm，磁铁中心为 0): ").strip()
    if s.lower() in ("q", "quit", "exit"):
        break
    try:
        z = float(s)
    except ValueError:
        print("⚠️ 请输入数字\n")
        continue

    # 3. 计算
    B = field_at(z, M)
    Bz = B[2]
    Bmag = np.linalg.norm(B)
    displacement = abs(z)  # 与中心点的轴向距离

    # 4. 输出
    print(f"\n  磁化强度 M   = {M:.1f} mT")
    print(f"  检测点 z     = {z:.3f} mm")
    print(f"  相对位移     = {displacement:.3f} mm  (沿轴线到中心的距离)")
    print(f"  Bz 读数      = {Bz:.4f} mT")
    print(f"  |B| 读数     = {Bmag:.4f} mT  (轴线上与 Bz 相同)")
    print(f"  相对中心点方向: {'上方(+z)' if z > 0 else ('下方(-z)' if z < 0 else '中心')}\n")

    if input("继续? (y/n): ").strip().lower() != "y":
        break