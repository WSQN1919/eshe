import numpy as np
from scipy.special import ellipe, ellipk

MU0 = 4.0 * np.pi * 1e-7


def _angular_integrals(A, B):
    """Return integrals of (A-B*cos(alpha))**(-3/2), with and without cos(alpha)."""
    j0 = np.empty_like(A)
    jcos = np.empty_like(A)
    small = np.abs(B) < 1e-4 * A

    ratio = B[small] / A[small]
    inv_a32 = A[small] ** -1.5
    j0[small] = (
        2 * np.pi * inv_a32
        * (1 + 15 * ratio**2 / 16 + 945 * ratio**4 / 1024)
    )
    jcos[small] = np.pi * inv_a32 * (
        1.5 * ratio + 105 * ratio**3 / 64
    )

    regular = ~small
    a = A[regular]
    b = B[regular]
    parameter = 2 * b / (a + b)
    j0[regular] = (
        4 * ellipe(parameter) / ((a - b) * np.sqrt(a + b))
    )
    jcos[regular] = (
        a * j0[regular] - 4 * ellipk(parameter) / np.sqrt(a + b)
    ) / b
    return j0, jcos


class rmag:
    '''
    M
    (mx,my,mz,sag=[tx,ty,tz])
    rcalc_bz(Rp,Zp)
    rcalc_br(Rp,Zp)
    change_coor(x,y,z)->r,Z
    printb(x,y,z,[qx,qy,qz])->B /G
    '''
    def __init__(self,a,H,M,mx,my,mz,sag):
        if a <= 0 or H <= 0:
            raise ValueError("磁铁半径和高度必须大于 0")
        if len(sag) != 3:
            raise ValueError("磁铁朝向必须是三维向量")
        sag = tuple(float(value) for value in sag)
        norm_squared = sum(value * value for value in sag)
        if not np.isfinite(norm_squared) or norm_squared <= 1e-12:
            raise ValueError("磁铁朝向不能为零向量")
        self.a=a
        self.H=H
        self.mx=mx
        self.my=my
        self.mz=mz
        self.sag=sag
        self.M=M

    def change_coor(self,xp,yp,zp):
        pmx = self.mx-xp
        pmy = self.my-yp
        pmz = self.mz-zp

        sag_f = (self.sag[0]**2 + self.sag[1]**2 + self.sag[2]**2)**0.5
        pm_f = (pmx**2 + pmy**2 + pmz**2)**0.5

        if pm_f == 0:
            # The observation point coincides with the magnet position.
            # Both radial coordinate and transverse field direction are zero at this point.
            return 0.0, 0.0, [
                self.sag[0] / sag_f,
                self.sag[1] / sag_f,
                self.sag[2] / sag_f,
            ], [0.0, 0.0, 0.0]

        dot_pmsag = (pmx*self.sag[0])+(pmy*self.sag[1])+(pmz*self.sag[2])
        cosxita = - (dot_pmsag)/(sag_f*pm_f)
        cosxita = float(np.clip(cosxita, -1.0, 1.0))
        
        Zp = cosxita*pm_f
        Rp = (1-cosxita**2)**0.5 * pm_f

        hat_zb = [self.sag[0]/sag_f,self.sag[1]/sag_f,self.sag[2]/sag_f]

        k = -dot_pmsag/(sag_f**2)
        sag_1 = [k*self.sag[0],k*self.sag[1],k*self.sag[2]]
        r_1 = [sag_1[0]+pmx,sag_1[1]+pmy,sag_1[2]+pmz]
        r_1 = [r_1[0]*(-1),r_1[1]*(-1),r_1[2]*(-1)]
        r_1f = (r_1[0]**2+r_1[1]**2+r_1[2]**2)**0.5
        if r_1f ==0:
            hat_rb = [0.3,0.3,0.3]
        else :
            hat_rb = [r_1[0]/r_1f,r_1[1]/r_1f,r_1[2]/r_1f]

        return Rp,Zp,hat_zb,hat_rb

    def printb(self,x,y,z,hsag):
        """Return the signed magnetic-field component along hsag, in gauss."""
        if len(hsag) != 3:
            raise ValueError("霍尔朝向必须是三维向量")
        hsag_f = (hsag[0]**2+hsag[1]**2+hsag[2]**2)**0.5
        if hsag_f == 0:
            raise ValueError("霍尔朝向不能为零向量")
        Rp,Zp, hat_zb, hat_rb = self.change_coor(x,y,z)
        Br = self.rcalc_br(Rp,Zp)
        Bz = self.rcalc_bz(Rp,Zp)

        Br_1 = [hat_rb[0]*Br,hat_rb[1]*Br,hat_rb[2]*Br]
        Bz_1 = [hat_zb[0]*Bz,hat_zb[1]*Bz,hat_zb[2]*Bz]
        B = [Br_1[0]+Bz_1[0],Br_1[1]+Bz_1[1],Br_1[2]+Bz_1[2]]

        hat_hsag = [hsag[0]/hsag_f,hsag[1]/hsag_f,hsag[2]/hsag_f]
        B = B[0]*hat_hsag[0]+B[1]*hat_hsag[1]+B[2]*hat_hsag[2]
        return B



    def _midpoint_fields(self, Rp, Zp, step_r, step_alpha):
        n_r = max(1, int(np.ceil(self.a / step_r)))
        dr = self.a / n_r
        R = (np.arange(n_r) + 0.5) * dr

        n_a = max(1, int(np.ceil(2.0 * np.pi / step_alpha)))
        d_alpha = 2.0 * np.pi / n_a
        alpha = (np.arange(n_a) + 0.5) * d_alpha

        R2d, A2d = np.meshgrid(R, alpha, indexing="ij")
        cos_a = np.cos(A2d)
        base = R2d**2 + Rp**2 - 2.0 * R2d * Rp * cos_a
        dz1 = self.H / 2.0 - Zp
        dz2 = self.H / 2.0 + Zp
        den1 = base + dz1**2
        den2 = base + dz2**2

        bz_integrand = R2d * (dz1 / den1**1.5 + dz2 / den2**1.5)
        br_integrand = (
            R2d * (Rp - R2d * cos_a)
            * (1.0 / den2**1.5 - 1.0 / den1**1.5)
        )
        scale = -self.M * MU0 * 1e4 / (4 * np.pi)
        factor = dr * d_alpha
        return (
            float(scale * bz_integrand.sum() * factor),
            float(scale * br_integrand.sum() * factor),
        )

    def rcalc_bz(self,Rp, Zp,step_r=0.01, step_alpha=0.01):
        """
        数值计算式 (4) 中的轴向磁场 B_Z，返回高斯（G）。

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
            α 方向的积分步长，单位 rad，默认 0.01。通常角向积分由椭圆积分
            解析计算；仅在场点位于端面圆盘范围内时用于数值回退。

        返回
        -------
        float
            B_Z，单位 G。磁化强度 self.M 使用 A/m；结果按 SI 公式乘 μ0，
            再乘 10^4 转换为高斯。函数当前不计算温度效应；若需要温度
            修正，可由调用方按 M(T) 更新 self.M 后再计算。
        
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

        n_r = max(1, int(np.ceil(self.a / step_r)))
        dr = self.a / n_r
        R = (np.arange(n_r) + 0.5) * dr
        dz1 = self.H / 2.0 - Zp
        dz2 = self.H / 2.0 + Zp
        if (dz1 == 0 or dz2 == 0) and 0 <= Rp <= self.a:
            return self._midpoint_fields(Rp, Zp, step_r, step_alpha)[0]

        B = 2.0 * R * Rp
        A1 = R**2 + Rp**2 + dz1**2
        A2 = R**2 + Rp**2 + dz2**2
        j0_1, _ = _angular_integrals(A1, B)
        j0_2, _ = _angular_integrals(A2, B)
        integrand = R * (dz1 * j0_1 + dz2 * j0_2)
        return float(-integrand.sum() * dr * self.M * MU0 * 1e4 / (4 * np.pi))

    def rcalc_br(self, Rp, Zp, step_r=0.01, step_alpha=0.01):
        """
        数值计算式 (3) 中的径向磁场 B_R，返回高斯（G）。

        Rp、Zp、self.a 和 self.H 的单位均为 mm；step_r 的单位为 mm，
        step_alpha 的单位为 rad（仅端面圆盘范围内的数值回退使用）。磁化强度 self.M
        使用 A/m；结果按 SI 公式乘 μ0，再乘 10^4 转换为高斯。函数当前
        不计算温度效应；若需要温度修正，可由调用方按 M(T) 更新 self.M。

        上下端面对径向分量的贡献符号相反，因此 Zp=0 时两项抵消。
        """
        if self.a <= 0 or self.H <= 0:
            raise ValueError("磁铁半径 self.a 和高度 self.H 必须大于 0")
        if step_r <= 0 or step_alpha <= 0:
            raise ValueError("积分步长 step_r 和 step_alpha 必须大于 0")

        n_r = max(1, int(np.ceil(self.a / step_r)))
        dr = self.a / n_r
        R = (np.arange(n_r) + 0.5) * dr
        dz1 = self.H / 2.0 - Zp
        dz2 = self.H / 2.0 + Zp
        if (dz1 == 0 or dz2 == 0) and 0 <= Rp <= self.a:
            return self._midpoint_fields(Rp, Zp, step_r, step_alpha)[1]

        B = 2.0 * R * Rp
        A1 = R**2 + Rp**2 + dz1**2
        A2 = R**2 + Rp**2 + dz2**2
        j0_1, jc_1 = _angular_integrals(A1, B)
        j0_2, jc_2 = _angular_integrals(A2, B)
        integrand = R * (Rp * (j0_2 - j0_1) - R * (jc_2 - jc_1))
        return float(-integrand.sum() * dr * self.M * MU0 * 1e4 / (4 * np.pi))

class rhall:
    '''
    hx,hy,hz,sag[],maxb/G
    '''
    def __init__(self,x,y,z,sag,maxb=1000):
        if len(sag) != 3:
            raise ValueError("霍尔朝向必须是三维向量")
        sag = tuple(float(value) for value in sag)
        norm_squared = sum(value * value for value in sag)
        if not np.isfinite(norm_squared) or norm_squared <= 1e-12:
            raise ValueError("霍尔朝向不能为零向量")
        if maxb < 0:
            raise ValueError("霍尔量程必须大于等于 0")
        self.hx = x
        self.hy = y
        self.hz = z
        self.sag = sag
        self.maxb = maxb

def myread(Hall,Mag):
    num = Mag.printb(Hall.hx,Hall.hy,Hall.hz,Hall.sag)
    if abs(num)>Hall.maxb:
        print("Bigger than Hall.max(B /G)!")
        return 
    return num

if __name__ == "__main__":
    mag=rmag(2,2,1150000,0,0,0,[0,0,1])
    for i in range(2,8,1):
        print(i,mag.printb(0,0,i,[0,0,-1]))
