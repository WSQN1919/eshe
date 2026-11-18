import mag_hall as mh
import time
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors
import re

class mhma:
    '''
    halls:[mh.rhall...]
    mags:[mh.rmag...]

    disp->read
    read_mat->read
    '''
    def __init__(self,nh,halls,mags,nm=None):
        self.nh = nh
        self.halls = halls
        self.mags = mags
        self.nm = len(mags) if nm is None else nm
        if len(mags) != self.nm:
            raise ValueError("nm must equal the number of magnets")
        if nh != len(halls):
            raise ValueError("nh must equal the number of Hall elements")
        self.initreads_mat()

    def disp(self,i,nxyz,nsag,Add = False):
        if i < 0 or i >= self.nm:
            raise IndexError("magnet index out of range")
        if len(nxyz) != 3:
            raise ValueError("nxyz must contain mx, my, mz")

        self.mags[i].mx=nxyz[0]
        self.mags[i].my=nxyz[1]
        self.mags[i].mz=nxyz[2]
        self.mags[i].sag=tuple(nsag)
        for j in range(self.nh):
            value = mh.myread(self.halls[j], self.mags[i])
            self.reads[i, j] = np.nan if value is None else value
        
        if not Add:
            return self.reads
        return self.adder()
    
    def initreads_mat(self):
        # NumPy storage reduces Python-level per-row allocation and enables vectorized summation.
        self.reads = np.zeros((self.nm, self.nh), dtype=float)
        for i in range(self.nh):
            for j in range(self.nm):
                value = mh.myread(self.halls[i], self.mags[j])
                self.reads[j, i] = np.nan if value is None else value
        return self.reads

    def adder(self):
        # NaNs mark out-of-range samples; only an all-invalid Hall remains invalid.
        valid_count = np.count_nonzero(~np.isnan(self.reads), axis=0)
        summed = np.nansum(self.reads, axis=0)
        return np.where(valid_count == 0, np.nan, summed)

    
def create_hall_grid(
    size=7,
    x_spacing=10.0,
    y_spacing=10.0,
    z=0.0,
    orientation=(0, 0, 1),
    maxb=1000,
):
    if size < 1:
        raise ValueError("Hall grid size must be at least 1")
    if size % 2 == 0:
        raise ValueError("Hall grid size must be odd so (0, 0) remains a center element")

    offset = size // 2
    halls = []
    for row in range(size):
        y = (offset - row) * y_spacing
        for column in range(size):
            x = (column - offset) * x_spacing
            halls.append(mh.rhall(x, y, z, orientation, maxb))
    return halls


def create_magnet_grid(x_spacing=10.0, y_spacing=10.0, z=7.0):
    mags = []
    for y in (y_spacing, 0.0, -y_spacing):
        for x in (-x_spacing, 0.0, x_spacing):
            mags.append(mh.rmag(3, 1, 1e6, x, y, z, [0, 0, 1]))
    return mags


def prompt_float(prompt, default):
    while True:
        response = input("{} [{:.4g}]: ".format(prompt, default)).strip()
        if not response:
            return default
        try:
            return float(response)
        except ValueError:
            print("请输入有效数字。")


def prompt_positive_float(prompt, default):
    while True:
        value = prompt_float(prompt, default)
        if value > 0:
            return value
        print("间距必须大于 0。")


def prompt_odd_integer(prompt, default):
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
        if value < 1:
            print("每边的个数必须大于 0。")
            continue
        if value % 2 == 0:
            print("每边的个数必须为奇数，以保留中心位置。")
            continue
        return value


def prompt_orientation(prompt, default=(0, 0, 1)):
    default_text = ",".join(str(value) for value in default)
    while True:
        response = input("{} [{}]: ".format(prompt, default_text)).strip()
        if not response:
            return tuple(default)
        # Accept ASCII comma, Chinese comma, semicolon, and whitespace.
        # Splitting on separators avoids locale/IME comma-format failures.
        normalized = re.sub(r"[，,;]", " ", response)
        parts = normalized.split()
        if len(parts) != 3:
            print("朝向需要三个数字，例如 0,0,1、0 0 -1 或 0，0，-1。")
            continue
        try:
            orientation = tuple(float(part) for part in parts)
        except ValueError:
            print("朝向需要三个有效数字，例如 0,0,1。")
            continue
        norm_squared = sum(value * value for value in orientation)
        if not np.isfinite(norm_squared) or norm_squared <= 1e-12:
            print("朝向不能为零向量。")
            continue
        return orientation


class HeatmapWindow:
    def __init__(self, vmin, vmax, grid_size=7, x_spacing=10.0, y_spacing=10.0):
        if vmin == vmax:
            vmin -= 0.5
            vmax += 0.5

        self.vmin = vmin
        self.vmax = vmax
        self.grid_size = grid_size
        self.x_spacing = x_spacing
        self.y_spacing = y_spacing
        self.texts = []
        plt.ion()
        self.figure, self.axis = plt.subplots(
            figsize=(9.0, 7.8),
            num="Magnetic Hall Distribution",
        )
        self.figure.canvas.manager.set_window_title(
            "Magnetic Hall {} x {} Distribution".format(
                grid_size,
                grid_size,
            )
        )

        boundaries = np.linspace(vmin, vmax, 17)
        self.norm = colors.BoundaryNorm(boundaries, 256)
        self.image = self.axis.imshow(
            np.zeros((grid_size, grid_size)),
            cmap="turbo",
            norm=self.norm,
            origin="upper",
            interpolation="nearest",
            aspect="equal",
        )
        offset = grid_size // 2
        x_positions = [
            (column - offset) * x_spacing
            for column in range(grid_size)
        ]
        y_positions = [
            (offset - row) * y_spacing
            for row in range(grid_size)
        ]
        self.axis.set_xticks(
            range(grid_size),
            labels=[str(round(value, 4)) for value in x_positions],
        )
        self.axis.set_yticks(
            range(grid_size),
            labels=[str(round(value, 4)) for value in y_positions],
        )
        self.axis.set_xlabel("Hall x / mm")
        self.axis.set_ylabel("Hall y / mm")
        self.axis.set_xticks(np.arange(-0.5, grid_size, 1), minor=True)
        self.axis.set_yticks(np.arange(-0.5, grid_size, 1), minor=True)
        self.axis.grid(which="minor", color="white", linewidth=2)
        self.axis.tick_params(which="minor", bottom=False, left=False)

        if grid_size <= 3:
            font_size = 14
        elif grid_size <= 5:
            font_size = 11
        elif grid_size <= 7:
            font_size = 9
        else:
            font_size = max(6, int(64 / grid_size))
        for row in range(grid_size):
            for column in range(grid_size):
                text = self.axis.text(
                    column,
                    row,
                    "",
                    ha="center",
                    va="center",
                    fontsize=font_size,
                    fontweight="bold",
                    color="white",
                )
                self.texts.append(text)

        self.colorbar = self.figure.colorbar(
            self.image,
            ax=self.axis,
            boundaries=boundaries,
            ticks=boundaries,
            format="%.1f",
        )
        self.colorbar.set_label("Combined field / G")
        self.figure.tight_layout()

    def update(self, readings, step, position):
        if len(readings) != self.grid_size * self.grid_size:
            raise ValueError(
                "The heatmap requires exactly {} readings".format(
                    self.grid_size * self.grid_size
                )
            )

        grid = np.asarray(
            [np.nan if value is None else value for value in readings],
            dtype=float,
        ).reshape(self.grid_size, self.grid_size)
        self.image.set_data(grid)
        for text, value in zip(self.texts, grid.flat):
            text.set_text("OVER" if np.isnan(value) else f"{value:.4g}")

        self.axis.set_title(
            "Step {:02d} / 30 | Central magnet mz = {:.2f} mm".format(
                step, position[2]
            )
        )
        self.figure.canvas.draw_idle()
        self.figure.canvas.flush_events()

    def keep_open(self):
        if not plt.fignum_exists(self.figure.number):
            return False
        self.figure.canvas.flush_events()
        return True


if __name__ == '__main__':
    MAGNET_X_SPACING = prompt_positive_float("磁铁 X 方向间距 / mm", 10.0)
    MAGNET_Y_SPACING = prompt_positive_float("磁铁 Y 方向间距 / mm", 10.0)
    HALL_GRID_SIZE = prompt_odd_integer("霍尔元件每边个数", 7)
    HALL_X_SPACING = prompt_positive_float("X 方向元件间距 / mm", 10.0)
    HALL_Y_SPACING = prompt_positive_float("Y 方向元件间距 / mm", 10.0)
    HALL_Z = 0.0
    HALL_ORIENTATION = prompt_orientation("霍尔朝向（x,y,z），空格间隔", (0, 0, 1))
    HALL_MAXB = 1000.0
    mags = create_magnet_grid(
        x_spacing=MAGNET_X_SPACING,
        y_spacing=MAGNET_Y_SPACING,
        z=7.0,
    )

    Halls = create_hall_grid(
        size=HALL_GRID_SIZE,
        x_spacing=HALL_X_SPACING,
        y_spacing=HALL_Y_SPACING,
        z=HALL_Z,
        orientation=HALL_ORIENTATION,
        maxb=HALL_MAXB,
    )
    test = mhma(len(Halls), Halls, mags)

    frames = []
    for i in range(30):
        mags[4].mz -= 0.1
        nxyz = [mags[4].mx,mags[4].my,mags[4].mz]
        readings = test.disp(4,nxyz,mags[4].sag,Add=True)
        frames.append((i + 1, nxyz, readings))

    finite_values = [
        value
        for _, _, readings in frames
        for value in readings
        if value is not None and np.isfinite(value)
    ]
    if not finite_values:
        raise RuntimeError("No finite Hall readings are available")

    window = HeatmapWindow(
        min(finite_values),
        max(finite_values),
        grid_size=HALL_GRID_SIZE,
        x_spacing=HALL_X_SPACING,
        y_spacing=HALL_Y_SPACING,
    )

    for step, position, readings in frames:
        if not window.keep_open():
            break
        window.update(readings, step=step, position=position)
        time.sleep(1)

    plt.ioff()