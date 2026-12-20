"""Destructive sampling, quality checks and descriptive figures."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image


def readPoints(path):
    d = pd.read_csv(path, dtype={"FieldID": str})
    cols = "PointID FieldID SowingDate SamplingDate Latitude Longitude DryAGB DryMatter FreshAGB".split()
    if (
        d[cols].isna().any().any()
        or not d.PointID.is_unique
        or not d.Stage.eq("Z65").all()
        or not d.Crop.eq("Barley").all()
    ):
        raise ValueError("Check identification, stage or missing data")
    for k in ["SowingDate", "SamplingDate"]:
        d[k] = pd.to_datetime(d[k], format="%m/%d/%Y")
    d["season"] = d.SowingDate.dt.year
    d["z65Das"] = (d.SamplingDate - d.SowingDate).dt.days
    d["leadDays"] = d.z65Das - 62
    if (
        not d.z65Das.between(63, 146).all()
        or not d.Latitude.between(-36, -29).all()
        or not d.Longitude.between(-59, -53).all()
    ):
        raise ValueError("Outside the Uruguay study window")
    if d.groupby("season").size().to_dict() != {2024: 64, 2025: 55} or d.groupby(
        "season"
    ).FieldID.nunique().to_dict() != {2024: 34, 2025: 46}:
        raise ValueError("Unexpected sampling inventory")
    return d


def audit(d, tolerance):
    a = d[
        ["PointID", "FieldID", "season", "DryAGB", "FreshAGB", "DryMatter", "z65Das"]
    ].copy()
    a["checkAGB"] = a.FreshAGB * a.DryMatter / 100
    a["difference"] = a.DryAGB - a.checkAGB
    if not (
        a.DryMatter.between(0, 100)
        & a.DryAGB.gt(0)
        & a.FreshAGB.gt(0)
        & a.difference.abs().le(tolerance)
    ).all():
        raise ValueError("Inspect biomass units and rounding")
    return a


def locationFigure(
    points,
    fields,
    *,
    mapCrs,
    margin,
    figSize,
    gridSize,
    zoom,
    fontSize,
    lineWidth,
    markerSize,
):
    """Aggregate one projected centroid per accepted field. Use the full inventory."""
    import contextily as ctx
    import geopandas as gpd
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Rectangle
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    if fields.empty:
        raise ValueError("No valid field polygons in the selected inventory.")
    centres = fields.to_crs(mapCrs).geometry.centroid
    sites = gpd.GeoDataFrame(
        points.copy(),
        geometry=gpd.points_from_xy(points.Longitude, points.Latitude),
        crs="EPSG:4326",
    ).to_crs(mapCrs)
    x0, y0, x1, y1 = pd.concat(
        [centres, sites.geometry], ignore_index=True
    ).total_bounds
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    half = max(x1 - x0, y1 - y0) / 2 + margin
    extent = (cx - half, cx + half, cy - half, cy + half)
    fig, ax = plt.subplots(figsize=figSize)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.98, bottom=0.02)
    hb = ax.hexbin(
        centres.x,
        centres.y,
        gridsize=gridSize,
        extent=extent,
        cmap="plasma",
        norm=LogNorm(vmin=1),
        linewidths=0.2,
        mincnt=1,
        alpha=1,
        zorder=2,
    )
    if int(hb.get_array().sum()) != len(fields):
        raise RuntimeError("Hexagon count differs from the accepted polygon count.")
    ax.set(xlim=extent[:2], ylim=extent[2:], aspect="equal")
    try:
        ctx.add_basemap(
            ax,
            crs=mapCrs,
            source=ctx.providers.OpenStreetMap.HOT,
            zoom=zoom,
            zorder=1,
            attribution_size=6,
        )
    except Exception:
        plt.close(fig)
        raise
    ax.set_aspect("equal")
    handles = []
    for year, color in [(2024, "cyan"), (2025, "limegreen")]:
        group = sites.loc[sites.season.eq(year)]
        group.plot(
            ax=ax,
            color=color,
            marker="o",
            markersize=markerSize * 15,
            edgecolors="black",
            linewidths=lineWidth * 0.1,
            zorder=4,
        )
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="none",
                markerfacecolor=color,
                markeredgecolor="darkgray",
                markersize=6,
                label=f"Biomass sampling {year}  (n = {len(group)})",
            )
        )
    years = sorted(fields.growingSeason.unique())
    period = (
        f"{years[0]}–{years[-1]}"
        if len(years) > 1 and len(years) == years[-1] - years[0] + 1
        else ", ".join(map(str, years))
    )
    handles.append(
        Patch(
            facecolor=plt.cm.plasma(0.65),
            edgecolor="none",
            label=f"Commercial fields {period}  (n = {len(fields):,})",
        )
    )
    ax.legend(
        handles=handles,
        loc="upper right",
        fontsize=fontSize,
        framealpha=1,
        edgecolor="black",
    )
    ax.set_axis_off()
    cbax = inset_axes(ax, width="5%", height="32%", loc="upper left", borderpad=1.2)
    cb = fig.colorbar(hb, cax=cbax)
    cb.set_label("Fields per hexagonal bin", fontsize=fontSize, labelpad=4)
    maximum = int(hb.get_array().max())
    ticks = [
        v
        for v in [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
        if v <= maximum
    ]
    cb.set_ticks(ticks, labels=list(map(str, ticks)))
    cbax.tick_params(labelsize=fontSize)
    cbax.yaxis.set_ticks_position("right")
    cbax.yaxis.set_label_position("right")
    fig.canvas.draw()
    box = cbax.get_tightbbox(fig.canvas.get_renderer()).transformed(
        ax.transAxes.inverted()
    )
    pad = 0.015
    ax.add_patch(
        Rectangle(
            (box.x0 - pad, box.y0 - pad),
            box.width + 2 * pad,
            box.height + 2 * pad,
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="black",
            linewidth=0.6,
            zorder=4.5,
            clip_on=False,
        )
    )
    cbax.set_zorder(5)
    return fig


def distribution(d):
    fig, axs = plt.subplots(2, 2, figsize=(8, 7), sharey="row", layout="constrained")
    for j, (y, g) in enumerate(d.groupby("season")):
        axs[0, j].set_title(f"{y} growing season (n = {len(g)})")
        for i, (v, label, edges) in enumerate(
            [
                (
                    "DryAGB",
                    "Aboveground dry biomass (kg ha$^{-1}$)",
                    np.linspace(0, 12500, 16),
                ),
                ("z65Das", "Days after sowing at Z$_{65}$", np.linspace(80, 150, 16)),
            ]
        ):
            a = axs[i, j]
            x = g[v]
            a.hist(x, bins=edges, color=["#398451", "#bd5151"][j])
            for val, typ, col, ls in [
                (x.median(), "Median", "black", "--"),
                (x.mean(), "Mean", "red", ":"),
            ]:
                a.axvline(val, ls=ls, color=col, label=f"{typ} = {val:,.0f}")
            a.set(xlabel=label, xlim=(edges[0], edges[-1]))
            if not j:
                a.set_ylabel("Frequency")
            a.legend(frameon=False, fontsize=8)
    return fig
