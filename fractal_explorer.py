"""
Fractal Explorer — interactive Mandelbrot / Julia / Burning Ship viewer.
Controls:
  Click          re-centre on clicked point
  Scroll wheel   zoom in / out
  m              Mandelbrot set
  j              Julia set  (move mouse to change constant)
  b              Burning Ship fractal
  c              cycle colour map
  r              reset view
  s              save current frame as PNG
"""

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.colors import PowerNorm
from datetime import datetime
import time

# ── resolution ────────────────────────────────────────────────────────────────
WIDTH, HEIGHT = 800, 600

# ── colour maps to cycle through ─────────────────────────────────────────────
CMAPS = ['inferno', 'viridis', 'plasma', 'magma', 'hot', 'cool', 'twilight']

# ── fractal modes ─────────────────────────────────────────────────────────────
MODE_MANDELBROT  = 'Mandelbrot'
MODE_JULIA       = 'Julia'
MODE_BURNING     = 'Burning Ship'


class FractalExplorer:
    def __init__(self):
        self.mode      = MODE_MANDELBROT
        self.cmap_idx  = 0
        self.julia_c   = complex(-0.7, 0.27)   # default Julia constant

        # view state
        self.reset_view()

        # matplotlib setup
        self.fig, self.ax = plt.subplots(figsize=(WIDTH / 100, HEIGHT / 100), dpi=100)
        self.fig.patch.set_facecolor('#0d0d0d')
        self.ax.set_axis_off()
        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)

        self.im = self.ax.imshow(
            np.zeros((HEIGHT, WIDTH)),
            origin='lower',
            extent=[self.xmin, self.xmax, self.ymin, self.ymax],
            cmap=CMAPS[self.cmap_idx],
        )

        self._connect_events()
        self._render()

    # ── view helpers ──────────────────────────────────────────────────────────
    def reset_view(self):
        self.xmin, self.xmax = -2.5, 1.0
        self.ymin, self.ymax = -1.25, 1.25
        self.zoom = 1.0

    @property
    def max_iter(self):
        """Increase iterations automatically as we zoom in."""
        return max(80, int(80 + 40 * np.log2(max(self.zoom, 1))))

    # ── fractal computation ───────────────────────────────────────────────────
    def _compute(self):
        x = np.linspace(self.xmin, self.xmax, WIDTH)
        y = np.linspace(self.ymin, self.ymax, HEIGHT)
        C = x[np.newaxis, :] + 1j * y[:, np.newaxis]

        if self.mode == MODE_JULIA:
            Z = C.copy()
            C = np.full_like(C, self.julia_c)
        elif self.mode == MODE_BURNING:
            Z = np.zeros_like(C)
        else:
            Z = np.zeros_like(C)

        iters  = np.zeros(C.shape, dtype=float)
        mask   = np.ones(C.shape,  dtype=bool)
        n      = self.max_iter

        for i in range(1, n + 1):
            if self.mode == MODE_BURNING:
                Z[mask] = (np.abs(Z[mask].real) + 1j * np.abs(Z[mask].imag)) ** 2 + C[mask]
            else:
                Z[mask] = Z[mask] ** 2 + C[mask]

            escaped       = mask & (np.abs(Z) > 2.0)
            # smooth colouring
            iters[escaped] = i - np.log2(np.log2(np.abs(Z[escaped]) + 1e-10) + 1e-10)
            mask[escaped]  = False

        iters[mask] = 0   # inside set → 0
        return iters

    # ── render ────────────────────────────────────────────────────────────────
    def _render(self):
        t0   = time.perf_counter()
        data = self._compute()
        dt   = time.perf_counter() - t0

        self.im.set_data(data)
        self.im.set_extent([self.xmin, self.xmax, self.ymin, self.ymax])
        self.im.set_cmap(CMAPS[self.cmap_idx])

        vmax = np.percentile(data[data > 0], 98) if data.max() > 0 else 1
        self.im.set_norm(PowerNorm(gamma=0.5, vmin=0, vmax=vmax))

        cx = (self.xmin + self.xmax) / 2
        cy = (self.ymin + self.ymax) / 2
        extra = f'  |  c = {self.julia_c:.4f}' if self.mode == MODE_JULIA else ''
        self.fig.suptitle(
            f'{self.mode}{extra}  |  zoom ×{self.zoom:.1f}  |  '
            f'centre ({cx:.4f}, {cy:.4f})  |  '
            f'{self.max_iter} iters  |  {dt*1000:.0f} ms',
            color='#aaaaaa', fontsize=8, y=0.01,
            fontfamily='monospace',
        )
        self.fig.canvas.draw_idle()

    # ── events ────────────────────────────────────────────────────────────────
    def _connect_events(self):
        self.fig.canvas.mpl_connect('button_press_event',  self._on_click)
        self.fig.canvas.mpl_connect('scroll_event',        self._on_scroll)
        self.fig.canvas.mpl_connect('key_press_event',     self._on_key)
        self.fig.canvas.mpl_connect('motion_notify_event', self._on_motion)

    def _on_click(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        cx, cy = event.xdata, event.ydata
        hw = (self.xmax - self.xmin) / 2
        hh = (self.ymax - self.ymin) / 2
        self.xmin, self.xmax = cx - hw, cx + hw
        self.ymin, self.ymax = cy - hh, cy + hh
        self._render()

    def _on_scroll(self, event):
        if event.inaxes != self.ax or event.xdata is None:
            return
        factor = 0.7 if event.button == 'up' else 1 / 0.7
        cx, cy = event.xdata, event.ydata
        self.xmin = cx + (self.xmin - cx) * factor
        self.xmax = cx + (self.xmax - cx) * factor
        self.ymin = cy + (self.ymin - cy) * factor
        self.ymax = cy + (self.ymax - cy) * factor
        self.zoom *= (1 / factor) if event.button == 'up' else factor
        self._render()

    def _on_key(self, event):
        if event.key == 'm':
            self.mode = MODE_MANDELBROT; self.reset_view(); self._render()
        elif event.key == 'j':
            self.mode = MODE_JULIA; self.reset_view()
            self.xmin, self.xmax = -1.8, 1.8
            self.ymin, self.ymax = -1.35, 1.35
            self._render()
        elif event.key == 'b':
            self.mode = MODE_BURNING; self.reset_view()
            self.xmin, self.xmax = -2.5, 1.5
            self.ymin, self.ymax = -0.2, 2.2
            self._render()
        elif event.key == 'c':
            self.cmap_idx = (self.cmap_idx + 1) % len(CMAPS); self._render()
        elif event.key == 'r':
            self.reset_view(); self._render()
        elif event.key == 's':
            fname = f'fractal_{datetime.now():%Y%m%d_%H%M%S}.png'
            self.fig.savefig(fname, dpi=150, bbox_inches='tight',
                             facecolor=self.fig.get_facecolor())
            print(f'Saved → {fname}')

    def _on_motion(self, event):
        """Update Julia constant live when in Julia mode."""
        if self.mode != MODE_JULIA or event.inaxes != self.ax or event.xdata is None:
            return
        self.julia_c = complex(event.xdata, event.ydata)
        self._render()

    def show(self):
        plt.show()


if __name__ == '__main__':
    explorer = FractalExplorer()
    explorer.show()
