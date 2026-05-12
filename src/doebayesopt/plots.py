from __future__ import annotations

import math
from typing import Sequence

import numpy as np
import pandas as pd


def _numeric_param_spec(project, name: str):
    if project is None:
        return None
    for p in getattr(project, "parameters", []):
        if p.name == name:
            return p
    return None


def _conditional_surface(project, xcol: str, ycol: str, utility_col: str, grid_n: int = 55) -> pd.DataFrame:
    """Evaluate expected utility on a conditional 2D grid.

    All parameters except xcol and ycol are held at expected_optimal when
    available, otherwise fixed_value, first categorical value, or midpoint.
    """
    from .project import GenericCandidateGenerator
    from .utility import expected_outcomes_dataframe

    pmap = {p.name: p for p in project.parameters}
    px, py = pmap.get(xcol), pmap.get(ycol)
    if px is None or py is None or px.kind == "categorical" or py.kind == "categorical":
        return pd.DataFrame()

    def base_value(p):
        if p.mode == "fixed" and p.fixed_value is not None:
            return p.fixed_value
        if p.expected_optimal is not None:
            return p.expected_optimal
        if p.kind == "categorical":
            return (p.values or [None])[0]
        return 0.5 * (float(p.low) + float(p.high))

    xv = np.linspace(float(px.low), float(px.high), grid_n)
    yv = np.linspace(float(py.low), float(py.high), grid_n)
    xx, yy = np.meshgrid(xv, yv)
    rows = []
    base = {p.name: base_value(p) for p in project.parameters}
    for a, b in zip(xx.ravel(), yy.ravel()):
        row = dict(base)
        row[xcol] = int(round(a)) if px.kind == "integer" else float(a)
        row[ycol] = int(round(b)) if py.kind == "integer" else float(b)
        rows.append(row)
    df = pd.DataFrame(rows)
    gen = GenericCandidateGenerator(project)
    df = gen.apply_constraints(df)
    if len(df) == 0:
        return df
    df = gen.add_cost_time(df)
    expected = expected_outcomes_dataframe(project, df)
    df = pd.concat([df.reset_index(drop=True), expected.reset_index(drop=True)], axis=1)
    return df


def pairwise_utility_figure(
    df: pd.DataFrame,
    parameters: Sequence[str],
    utility_col: str = "expected_utility",
    max_parameters: int | None = None,
    figsize_per_panel: float = 1.70,
    point_size: float = 11.0,
    project=None,
    upper_mode: str = "conditional",
    title: str | None = None,
):
    """Create a static pairwise design-space figure.

    Layout
    ------
    - diagonal: marginal histograms of selected/sampled DOE points
    - lower triangle: sampled points colored by utility
    - upper triangle:
        * conditional expected utility surface if `project` is provided
        * otherwise a smoothed interpolation from sampled points

    Why conditional surfaces?
    -------------------------
    A pairwise interpolation of a high-dimensional DOE projection can look
    jagged, even when the underlying model is smooth, because every point in the
    2D plane has different values for all other parameters. Conditional surfaces
    hold all non-displayed parameters at their expected optima and therefore show
    the clean two-variable slice usually expected in a response-surface figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from scipy.interpolate import griddata
    from scipy.ndimage import gaussian_filter

    cols = [c for c in parameters if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if max_parameters is not None:
        cols = cols[:max_parameters]
    if len(cols) < 2:
        fig, ax = plt.subplots(figsize=(5, 3))
        ax.text(0.5, 0.5, "Need at least two numeric parameters for pairwise plot", ha="center", va="center")
        ax.axis("off")
        return fig

    data = df[cols].apply(pd.to_numeric, errors="coerce")
    if utility_col in df:
        utility = pd.to_numeric(df[utility_col], errors="coerce")
    elif "utility" in df:
        utility = pd.to_numeric(df["utility"], errors="coerce")
        utility_col = "utility"
    else:
        utility = pd.Series(np.zeros(len(df)), index=df.index)
        utility_col = "utility"

    mask = data.notna().all(axis=1) & utility.notna()
    data = data.loc[mask]
    utility = utility.loc[mask]

    n = len(cols)
    fig, axes = plt.subplots(
        n,
        n,
        figsize=(figsize_per_panel * n + 1.6, figsize_per_panel * n + 1.0),
        squeeze=False,
        constrained_layout=False,
    )

    u = utility.to_numpy(float)
    if len(u) == 0 or not np.isfinite(u).any():
        u = np.zeros(len(data), dtype=float)
    finite_u = u[np.isfinite(u)]
    if finite_u.size and np.nanmax(finite_u) > np.nanmin(finite_u):
        vmin, vmax = np.nanpercentile(finite_u, [2, 98])
        if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
            vmin, vmax = float(np.nanmin(finite_u)), float(np.nanmax(finite_u))
    else:
        vmin, vmax = 0.0, 1.0

    # If conditional surfaces are available, use their range too so upper/lower
    # panels share a sensible color scale.
    conditional_cache: dict[tuple[str, str], pd.DataFrame] = {}
    if project is not None and upper_mode == "conditional":
        vals = []
        for i, ycol in enumerate(cols):
            for j, xcol in enumerate(cols):
                if i < j:
                    sdf = _conditional_surface(project, xcol, ycol, utility_col="expected_utility", grid_n=55)
                    conditional_cache[(xcol, ycol)] = sdf
                    if len(sdf) and "expected_utility" in sdf:
                        vals.append(pd.to_numeric(sdf["expected_utility"], errors="coerce"))
        if vals:
            allv = pd.concat(vals).dropna().to_numpy(float)
            if allv.size and np.nanmax(allv) > np.nanmin(allv):
                vmin2, vmax2 = np.nanpercentile(allv, [2, 98])
                if np.isfinite(vmin2) and np.isfinite(vmax2) and vmin2 != vmax2:
                    vmin, vmax = min(vmin, vmin2), max(vmax, vmax2)

    norm = Normalize(vmin=vmin, vmax=vmax)
    cmap = "RdBu_r"

    for i, ycol in enumerate(cols):
        for j, xcol in enumerate(cols):
            ax = axes[i, j]
            x = data[xcol].to_numpy(float)
            y = data[ycol].to_numpy(float)

            if i == j:
                bins = min(14, max(5, int(math.sqrt(max(1, len(x))))))
                ax.hist(x, bins=bins, color="#d9d9d9", edgecolor="#5c5c5c", linewidth=0.45)
                ax.set_yticks([])
            elif i > j:
                ax.scatter(x, y, c=u, cmap=cmap, norm=norm, s=point_size, alpha=0.82, linewidths=0)
            else:
                plotted = False
                if project is not None and upper_mode == "conditional":
                    sdf = conditional_cache.get((xcol, ycol))
                    if sdf is not None and len(sdf) and "expected_utility" in sdf:
                        sx = pd.to_numeric(sdf[xcol], errors="coerce").to_numpy(float)
                        sy = pd.to_numeric(sdf[ycol], errors="coerce").to_numpy(float)
                        su = pd.to_numeric(sdf["expected_utility"], errors="coerce").to_numpy(float)
                        good = np.isfinite(sx) & np.isfinite(sy) & np.isfinite(su)
                        sx, sy, su = sx[good], sy[good], su[good]
                        try:
                            if len(np.unique(sx)) >= 3 and len(np.unique(sy)) >= 3 and len(su) >= 10:
                                xi = np.linspace(np.nanmin(sx), np.nanmax(sx), 70)
                                yi = np.linspace(np.nanmin(sy), np.nanmax(sy), 70)
                                xx, yy = np.meshgrid(xi, yi)
                                zz = griddata((sx, sy), su, (xx, yy), method="linear")
                                if np.isnan(zz).any():
                                    zz_near = griddata((sx, sy), su, (xx, yy), method="nearest")
                                    zz = np.where(np.isnan(zz), zz_near, zz)
                                # light smoothing only; keeps boundaries while reducing raster noise
                                zz = gaussian_filter(zz, sigma=0.7)
                                ax.contourf(xx, yy, zz, levels=14, cmap=cmap, norm=norm, alpha=0.95)
                                ax.contour(xx, yy, zz, levels=5, colors="#333333", linewidths=0.30, alpha=0.35)
                                plotted = True
                        except Exception:
                            plotted = False
                if not plotted:
                    try:
                        good = np.isfinite(x) & np.isfinite(y) & np.isfinite(u)
                        xg, yg, ug = x[good], y[good], u[good]
                        if len(np.unique(xg)) < 3 or len(np.unique(yg)) < 3 or len(ug) < 10:
                            raise ValueError("not enough unique points")
                        xi = np.linspace(np.nanmin(xg), np.nanmax(xg), 60)
                        yi = np.linspace(np.nanmin(yg), np.nanmax(yg), 60)
                        xx, yy = np.meshgrid(xi, yi)
                        zz = griddata((xg, yg), ug, (xx, yy), method="linear")
                        if np.isnan(zz).any():
                            zz_near = griddata((xg, yg), ug, (xx, yy), method="nearest")
                            zz = np.where(np.isnan(zz), zz_near, zz)
                        zz = gaussian_filter(zz, sigma=0.7)
                        ax.contourf(xx, yy, zz, levels=12, cmap=cmap, norm=norm, alpha=0.95)
                        ax.contour(xx, yy, zz, levels=5, colors="#333333", linewidths=0.30, alpha=0.45)
                    except Exception:
                        ax.scatter(x, y, c=u, cmap=cmap, norm=norm, s=point_size, alpha=0.65, linewidths=0)

            if i < n - 1:
                ax.set_xticklabels([])
            else:
                ax.set_xlabel(xcol, fontsize=8)
            if j > 0:
                ax.set_yticklabels([])
            else:
                ax.set_ylabel(ycol, fontsize=8)
            ax.tick_params(axis="both", labelsize=7, length=2, pad=1)
            ax.grid(False)

    fig.subplots_adjust(left=0.08, right=0.90, bottom=0.08, top=0.92, wspace=0.08, hspace=0.08)
    cax = fig.add_axes([0.92, 0.18, 0.018, 0.64])
    sm = ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label(utility_col if upper_mode != "conditional" else "utility / expected utility", fontsize=9)
    cbar.ax.tick_params(labelsize=7)
    if title is None:
        title = "Sampled design space and conditional pairwise utility surfaces"
        if project is None or upper_mode != "conditional":
            title = "Sampled design space and interpolated pairwise utility surfaces"
    fig.suptitle(title, fontsize=12, y=0.985)
    return fig
