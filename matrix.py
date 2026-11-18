"""Magnet/Hall models and matrix configuration APIs."""

import mag_hall as mh
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import colors

class mhma:
    '''
    halls:[mh.rhall...]
    mags:[mh.rmag...]

    disp->read
    read_mat->read
    '''
    def __init__(self, nh=None, halls=None, mags=None, nm=None):
        self.mag_types = {}
        self.hall_types = {}
        self.mag_type_by_index = ()
        self.hall_type_by_index = ()
        self.magnet_positions = ()
        self.hall_positions = ()

        if nh is None and halls is None and mags is None:
            self.nh = 0
            self.nm = 0
            self.halls = []
            self.mags = []
            self.reads = np.empty((0, 0), dtype=float)
            return
        if halls is None or mags is None or nh is None:
            raise ValueError("nh, halls, and mags must be provided together")

        self.nh = nh
        self.halls = halls
        self.mags = mags
        self.nm = len(mags) if nm is None else nm
        if len(mags) != self.nm:
            raise ValueError("nm must equal the number of magnets")
        if nh != len(halls):
            raise ValueError("nh must equal the number of Hall elements")
        self.initreads_mat()

    def define_types(self, mag_types, hall_types):
        """Register named magnet and Hall element specifications."""
        if not mag_types or not hall_types:
            raise ValueError("at least one magnet type and one Hall type are required")

        normalized_mags = {}
        for name, spec in mag_types.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("magnet type names must be non-empty strings")
            try:
                a = float(spec["a"])
                height = float(spec["H"])
                magnetization = float(spec["M"])
                orientation = tuple(float(value) for value in spec["sag"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    "magnet types require numeric a, H, M, and a 3D sag"
                ) from error
            if not all(np.isfinite(value) for value in (a, height, magnetization)):
                raise ValueError("magnet type parameters must be finite")
            mh.rmag(a, height, magnetization, 0.0, 0.0, 0.0, orientation)
            normalized_mags[name] = {
                "a": a,
                "H": height,
                "M": magnetization,
                "sag": orientation,
            }

        normalized_halls = {}
        for name, spec in hall_types.items():
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Hall type names must be non-empty strings")
            try:
                orientation = tuple(float(value) for value in spec["sag"])
                maxb = float(spec["maxb"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(
                    "Hall types require a 3D sag and numeric maxb"
                ) from error
            if not np.isfinite(maxb):
                raise ValueError("Hall type maxb must be finite")
            mh.rhall(0.0, 0.0, 0.0, orientation, maxb)
            normalized_halls[name] = {"sag": orientation, "maxb": maxb}

        self.mag_types = normalized_mags
        self.hall_types = normalized_halls
        return self.mag_types, self.hall_types

    @staticmethod
    def _normalize_positions(positions, label):
        try:
            result = tuple(
                tuple(float(coordinate) for coordinate in position)
                for position in positions
            )
        except (TypeError, ValueError) as error:
            raise ValueError(
                "{} positions must be sequences of three numbers".format(label)
            ) from error
        if not result or any(
            len(position) != 3
            or not all(np.isfinite(coordinate) for coordinate in position)
            for position in result
        ):
            raise ValueError(
                "{} positions must contain finite 3D coordinates".format(label)
            )
        return result

    def configure_geometry(self, magnet_positions, hall_positions):
        """Set the 3D position of every magnet and Hall element by index."""
        magnet_positions = self._normalize_positions(magnet_positions, "magnet")
        hall_positions = self._normalize_positions(hall_positions, "Hall")
        self.magnet_positions = magnet_positions
        self.hall_positions = hall_positions
        self.nm = len(self.magnet_positions)
        self.nh = len(self.hall_positions)
        return self.nm, self.nh

    @staticmethod
    def _normalize_assignment(assignments, count, known_types, label):
        if isinstance(assignments, dict):
            if set(assignments) != set(range(count)):
                raise ValueError(
                    "{} assignments must define every index from 0 to {}".format(
                        label, count - 1
                    )
                )
            assignments = [assignments[index] for index in range(count)]
        else:
            try:
                assignments = list(assignments)
            except TypeError as error:
                raise ValueError(
                    "{} assignments must be a sequence or index mapping".format(
                        label
                    )
                ) from error
        if len(assignments) != count:
            raise ValueError(
                "{} assignments must contain exactly {} type names".format(
                    label, count
                )
            )
        for index, name in enumerate(assignments):
            if not isinstance(name, str) or name not in known_types:
                raise ValueError(
                    "unknown {} type {!r} at index {}".format(label, name, index)
                )
        return assignments

    def assign_types(self, magnet_type_by_index, hall_type_by_index):
        """Instantiate the configured elements using their per-index type names."""
        if not self.mag_types or not self.hall_types:
            raise ValueError("define_types must be called before assign_types")
        if not self.magnet_positions or not self.hall_positions:
            raise ValueError(
                "configure_geometry must be called before assign_types"
            )

        magnet_assignments = self._normalize_assignment(
            magnet_type_by_index, self.nm, self.mag_types, "magnet"
        )
        hall_assignments = self._normalize_assignment(
            hall_type_by_index, self.nh, self.hall_types, "Hall"
        )
        self.mag_type_by_index = tuple(magnet_assignments)
        self.hall_type_by_index = tuple(hall_assignments)
        self.mags = [
            mh.rmag(
                **self.mag_types[type_name],
                mx=position[0],
                my=position[1],
                mz=position[2],
            )
            for position, type_name in zip(
                self.magnet_positions, magnet_assignments
            )
        ]
        self.halls = [
            mh.rhall(
                position[0],
                position[1],
                position[2],
                **self.hall_types[type_name],
            )
            for position, type_name in zip(self.hall_positions, hall_assignments)
        ]
        return self.initreads_mat()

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


def create_grid_positions(rows, columns, x_spacing, y_spacing, z):
    if rows < 1 or columns < 1:
        raise ValueError("grid rows and columns must be at least 1")
    if not all(
        np.isfinite(value) for value in (x_spacing, y_spacing, z)
    ):
        raise ValueError("grid geometry must be finite")
    return [
        (
            (column - (columns - 1) / 2) * x_spacing,
            ((rows - 1) / 2 - row) * y_spacing,
            z,
        )
        for row in range(rows)
        for column in range(columns)
    ]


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