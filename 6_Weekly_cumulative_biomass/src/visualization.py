"""Spatial weekly estimates at native pixel centres, without spatial interpolation."""
import math

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import Normalize
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.ticker import StrMethodFormatter


def _polygonPath(boundary):
    """Compound path preserves holes and multipart boundaries."""
    from shapely.geometry.polygon import orient

    parts = boundary.geoms if boundary.geom_type == "MultiPolygon" else [boundary]
    paths = []
    for part in parts:
        p = orient(part, sign=1.0)
        for ring in [p.exterior, *p.interiors]:
            xy = np.asarray(ring.coords)
            codes = np.full(len(xy), Path.LINETO, dtype=np.uint8)
            codes[0], codes[-1] = Path.MOVETO, Path.CLOSEPOLY
            paths.append(Path(xy, codes))
    return Path.make_compound_path(*paths)


def weeklyMaps(pixels, biomass, boundary, z65Das=None, pixelSize=20, maximumBiomass=None,
               figureSize=None):
    """One common scale and spatial extent; nominal 20 m squares at stored centres."""
    x = pixels[["easting", "northing"]].to_numpy(dtype=float)
    biomass = np.asarray(biomass, dtype=float)
    if (biomass.ndim != 2 or len(x) != len(biomass) or not len(x)
            or not 1 <= biomass.shape[1] <= 21 or not np.isfinite(biomass).all()
            or (biomass < 0).any() or not np.isfinite(x).all() or pixelSize <= 0):
        raise ValueError("Invalid spatial biomass arrays.")
    if maximumBiomass is None:
        maximumBiomass = max(1000, 1000 * math.ceil(biomass.max() / 1000))
    if maximumBiomass <= 0 or maximumBiomass < biomass.max():
        raise ValueError("Choose a common upper limit at least as large as the maximum biomass.")
    norm = Normalize(vmin=0, vmax=maximumBiomass)
    path = _polygonPath(boundary)
    half = pixelSize / 2
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    squares = x[:, None, :] + corners
    xmin, ymin, xmax, ymax = boundary.bounds
    pad = max(xmax - xmin, ymax - ymin) * .025
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    radius = max(xmax - xmin, ymax - ymin) / 2 + pad
    columns = 4
    rows = math.ceil(biomass.shape[1] / columns)
    if figureSize is None:
        figureSize = (8.5, rows * 1.86 + .7)
    fig, axes = plt.subplots(rows, columns, figsize=figureSize, squeeze=False, layout="constrained")
    zWeek = None if z65Das is None else int(z65Das // 7)
    collection = None
    for week, ax in enumerate(axes.flat):
        if week >= biomass.shape[1]:
            ax.set_axis_off()
            continue
        highlight = week == zWeek
        # No raster interpolation or filling of missing pixels. Clip nominal squares
        # to the polygon; coordinates remain exactly those from Module 1.
        collection = PolyCollection(squares, array=biomass[:, week],
                                    cmap="YlGn", norm=norm, linewidths=0, antialiased=False)
        ax.add_collection(collection)
        outline = PathPatch(path, facecolor="none", edgecolor="#777777", linewidth=.5, zorder=3)
        ax.add_patch(outline)
        collection.set_clip_path(outline)
        ax.set(xlim=(cx - radius, cx + radius), ylim=(cy - radius, cy + radius),
               aspect="equal", xticks=[], yticks=[])
        ax.set_title(f"Week {week}" + (r" ($Z_{65}$)" if highlight else "")
                     + f"\n{7 * week}–{7 * week + 6} DAS",
                     fontsize=9, fontweight="bold" if highlight else "normal", pad=3)
        label = "Encoder" if week < 8 else "Encoder*" if week == 8 else "Forecast"
        ax.text(.025, .975, label, ha="left", va="top", transform=ax.transAxes,
                fontsize=6.5, bbox=dict(facecolor="white", edgecolor="none", alpha=.86, pad=1.0))
        for spine in ax.spines.values():
            spine.set_linewidth(1.6 if highlight else .55)
    cbar = fig.colorbar(collection, ax=list(axes.flat), orientation="horizontal",
                        shrink=.76, aspect=45, pad=.025)
    cbar.set_label(r"Cumulative aboveground biomass ($\mathrm{kg\,ha^{-1}}$)", fontsize=10)
    cbar.ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    cbar.ax.tick_params(labelsize=8)
    if biomass.shape[1] > 8:
        fig.supxlabel("*Week 8 includes the transition to the first forecast NDVI anchor.", fontsize=7)
    return fig


def fieldTrajectory(weekly, daily, z65Das=None):
    """Show mean daily accumulation and spatial quantiles at weekly ends."""
    fig, ax = plt.subplots(figsize=(8, 3.5), layout="constrained")
    ax.fill_between(weekly.endDas, weekly.p10AGB, weekly.p90AGB, color="#4b9965",
                    alpha=.18, label="10th–90th pixel percentiles")
    ax.plot(daily.das, daily.meanAGB, color="#17643a", lw=1.7, label="Field pixel mean")
    ax.scatter(weekly.endDas, weekly.meanAGB, color="#17643a", s=15, zorder=3,
               label="Weekly endpoints")
    ax.axvline(62, color="gray", linestyle="--", lw=1, label="Forecast issued at 62 DAS")
    if z65Das is not None:
        ax.axvline(z65Das, color="black", linestyle=":", lw=1,
                   label=r"Median sampled $Z_{65}$ DAS")
    ax.set(xlim=(0, int(daily.das.max())), ylim=(0, None), xlabel="Days after sowing",
           ylabel=r"Cumulative AGB ($\mathrm{kg\,ha^{-1}}$)")
    ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=.2)
    return fig
