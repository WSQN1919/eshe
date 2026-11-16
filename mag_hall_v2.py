import numpy as np
import csv
from scipy.special import ellipk  # 导入第一类完全椭圆积分

class rmag:
    '''
    圆柱形永磁体磁场计算类（基于等效磁荷法与椭圆积分降维）
    '''
    def __init__(self, a, H, M, mx, my, mz, sag):
        self.a = float(a)       # 半径 (mm)
        self.H = float(H)       # 高度 (mm)
        self.M = float(M)       # 磁化强度 (A/m)
        self.mx = mx
        self.my = my
        self.mz = mz
        self.sag = sag

    def rcalc_bz(self, Rp, Zp, step_r=0.01, scale=4 * np.pi * 1e-7):
        """
        计算圆柱磁铁在空间任意点产生的 B_Z 积分分量
        
        参数
        ----------
        Rp : float
            场点 P 到磁铁轴线的径向距离 (mm)
        Zp : float
            场点 P 相对磁铁中心平面的高度 (mm)，向上为正
        step_r : float, 可选
            R 方向的积分步长 (mm)，默认 0.01
        scale : float, 可选
            全局缩放系数。若需要得到真实的 B_Z (T)，可传入 mu0/(4*pi) 等。
            默认值为 1.0，返回纯数学积分结果。
        """
        if self.a <= 0 or self.H <= 0:
            raise ValueError("磁铁半径 a 和高度 H 必须大于 0")
        if step_r <= 0:
            raise ValueError("积分步长 step_r 必须大于 0")

        # 1. 构建一维径向网格（中点法）
        n_r = max(1, int(np.ceil(self.a / step_r)))
        dr = self.a / n_r
        R = (np.arange(n_r) + 0.5) * dr  # 形状: (n_r,)

        # 2. 计算上下端面到观察点的垂直距离
        dz1 = self.H / 2.0 - Zp  # 上端面贡献
        dz2 = self.H / 2.0 + Zp  # 下端面贡献

        # 3. 向量化计算椭圆积分参数
        A1 = R**2 + Rp**2 + dz1**2
        B1 = 2.0 * R * Rp
        A2 = R**2 + Rp**2 + dz2**2
        B2 = 2.0 * R * Rp

        # 防止除零或 k^2 > 1 导致的数值错误
        eps = 1e-15
        
        # 计算 k^2 = 2B / (A - B)
        k1_sq = np.where(B1 > eps, 2.0 * B1 / (A1 - B1 + eps), 0.0)
        k2_sq = np.where(B2 > eps, 2.0 * B2 / (A2 - B2 + eps), 0.0)
        
        # 限制 k^2 在 [0, 1) 之间，防止椭圆积分报错
        k1_sq = np.clip(k1_sq, 0, 1 - eps)
        k2_sq = np.clip(k2_sq, 0, 1 - eps)

        # 4. 调用 scipy 的第一类完全椭圆积分 K(k^2)
        K1 = ellipk(k1_sq)
        K2 = ellipk(k2_sq)

        # 5. 组装积分项
        denom1 = (A1 - B1) ** 1.5
        denom2 = (A2 - B2) ** 1.5
        
        # 避免分母为 0
        denom1 = np.where(denom1 > eps, denom1, eps)
        denom2 = np.where(denom2 > eps, denom2, eps)

        integrand = R * (dz1 * 4.0 * K1 / denom1 + dz2 * 4.0 * K2 / denom2)

        # 6. 执行一维积分
        # 注意：由于坐标是 mm，积分 dR 需要乘以 1e-3 转换为 m
        result = - self.M * np.sum(integrand) * dr * 1e-3 * scale

        return float(result)

if __name__ == "__main__":
    # 1. 定义磁铁基本参数
    MU0 = 4 * np.pi * 1e-7       # 真空磁导率 (T·m/A)
    a = 5.0                      # 磁铁半径 (mm)
    H = 10.0                     # 磁铁高度 (mm)
    M = 1.0e6                    # 磁化强度 (A/m)，约等于 N52 钕铁硼磁铁
    
    # 初始化模型
    magnet = rmag(a=a, H=H, M=M, mx=0, my=0, mz=1, sag=[0,0,0])

    # 2. 定义要计算的 R-Z 网格范围
    r_points = np.linspace(0, 15, 16)   # 径向范围: 0 ~ 15 mm (16个点)
    z_points = np.linspace(-15, 15, 31) # 轴向范围: -15 ~ 15 mm (31个点)

    # 3. 生成表格数据
    table_data = [["R (mm)", "Z (mm)", "Bz (T)"]]  # CSV 表头
    
    print("正在计算 Bz 分布，请稍候...")
    for r in r_points:
        for z in z_points:
            # 传入 scale=MU0 获取真实的特斯拉(T)单位磁场
            bz = magnet.rcalc_bz(Rp=r, Zp=z, step_r=0.05, scale=MU0)
            table_data.append([f"{r:.2f}", f"{z:.2f}", f"{bz:.6e}"])
            
    print("计算完成！")

    # 4. 导出为 CSV 表格
    csv_filename = "Bz_distribution.csv"
    with open(csv_filename, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerows(table_data)
        
    print(f"数据已成功保存至 {csv_filename}，共 {len(table_data)-1} 个数据点。")