import numpy as np
import csv
from pathlib import Path

class rmag:
    '''
    M
    (mx,my,mz,sag=[tx,ty,tz])
    rcalc_bz(Rp,Zp)
    rcalc_br(Rp,Zp)
    change_coor(x,y,z)->r,Z
    printb(x,y,z,[qx,qy,qz])->B /T
    '''
    def __init__(self,a,H,M,mx,my,mz,sag):
        self.a=a
        self.H=H
        self.mx=mx
        self.my=my
        self.mz=mz
        self.sag=sag
        self.M=M

    def rcalc_bz(self,Rp, Zp,step_r=0.01, step_alpha=0.01):
        """
        数值计算式 (4) 中 B_Z 的积分部分（忽略常量 μ0）。

        参数
        ----------
        Rp : float
            场点 P 到磁铁轴线的径向距离 R_P，单位 mm。
        Zp : float
            场点 P 相对磁铁中心平面的高度 Z_P，单位 mm（向上为正）。
        self.a : float
            圆柱磁铁半径，单位 mm。
        self.H : float
            圆柱磁铁高度，单位 mm。
        step_r : float, 可选
            R 方向的积分步长，单位 mm，默认 0.01。
        step_alpha : float, 可选
            α 方向的积分步长，单位 rad，默认 0.01。

        返回
        -------
        float
            积分值 K。若需要 B_Z，则 B_Z = μ0 * K。
        
        原理：
        B_Z(R_P, 0, Z_P) = -(μ0 M / 4π) ∫∫ [
          R (H/2 - Z_P) / [R² + (H/2 - Z_P)² + R_P² - 2 R R_P cosα]^(3/2)
            + R (H/2 + Z_P) / [R² + (H/2 + Z_P)² + R_P² - 2 R R_P cosα]^(3/2)
            ] dR dα
        积分域：R ∈ [0, a]，α ∈ [0, 2π]（a 为磁铁半径，H 为磁铁高度）。
        """
        if self.a <= 0 or self.H <= 0:
            raise ValueError("磁铁半径 self.a 和高度 self.H 必须大于 0")
        if step_r <= 0 or step_alpha <= 0:
            raise ValueError("积分步长 step_r 和 step_alpha 必须大于 0")

        # ---- R 方向网格（中点）----
        n_r = max(1, int(np.ceil(self.a / step_r)))
        dr = self.a / n_r                      # 实际步长，保证正好覆盖 [0, self.a]
        R = (np.arange(n_r) + 0.5) * dr

        # ---- α 方向网格（中点）----
        n_a = max(1, int(np.ceil(2.0 * np.pi / step_alpha)))
        d_alpha = 2.0 * np.pi / n_a       # 实际步长，保证正好覆盖 [0, 2π]
        alpha = (np.arange(n_a) + 0.5) * d_alpha

        # 网格化，便于一次性向量化计算
        R2d, A2d = np.meshgrid(R, alpha, indexing="ij")
        cos_a = np.cos(A2d)
        two_R_Rp_cos = 2.0 * R2d * Rp * cos_a
        base = R2d ** 2 + Rp ** 2 - two_R_Rp_cos

        # 上下两个端面各贡献一项
        dz1 = self.H / 2.0 - Zp
        dz2 = self.H / 2.0 + Zp

        den1 = base + dz1 ** 2
        den2 = base + dz2 ** 2

        integrand = R2d * (dz1 / den1 ** 1.5 + dz2 / den2 ** 1.5)

        return float(-integrand.sum() * dr * d_alpha*self.M/(4*np.pi))

