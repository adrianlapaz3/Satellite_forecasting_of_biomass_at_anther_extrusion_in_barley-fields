"""Illustrative NDVI trajectory, independent of the evaluation statistics."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter, MaxNLocator
from matplotlib.lines import Line2D

from . import modelComparison as comparison
from . import visualization

FIGURE_NAME = "singlePixelNdviTimeSeries"
SELECTION_RULE = "maximum decoder observations; minimum reconstructed encoder bins; middle sorted pixel ID"


def selectPixel(test, fieldId, row=None):
    """Select within one Test field by coverage, without using predictions."""
    arrays = test["arrays"]
    fieldRows = test["fields"].loc[test["fields"].fieldId.astype(str).eq(str(fieldId))]
    if len(fieldRows) != 1:
        raise ValueError(f"Expected exactly one Test field with ID {fieldId}.")
    field = fieldRows.iloc[0]
    lo, hi = int(field.startRow), int(field.endRow)
    if hi <= lo:
        raise ValueError(f"No forecast pixels in Test field {fieldId}.")
    if row is not None:
        if not lo <= row < hi:
            raise ValueError(f"Example row {row} is not in field {fieldId}.")
        return int(row)

    candidates = np.arange(lo, hi)
    observed = arrays["targetObservedMask"][lo:hi].sum(axis=1)
    candidates = candidates[observed == observed.max()]
    if observed.max() == 0:
        raise ValueError(f"Test field {fieldId} has no observed decoder values.")
    reconstructed = arrays["isReconstructed"][candidates].sum(axis=1)
    candidates = candidates[reconstructed == reconstructed.min()]
    candidates = candidates[np.argsort(arrays["pixelId"][candidates], kind="stable")]
    return int(candidates[len(candidates) // 2])


def buildFigure(test, registry, fieldId, row=None, primarySeed=42):
    """Use the original bin/DAS figure style and unmodified weekly values."""
    requestedRow = row
    row = selectPixel(test, fieldId, row)
    arrays = test["arrays"]
    encoder = np.asarray(arrays["ndviEncoder"][row])
    reconstructed = np.asarray(arrays["isReconstructed"][row], dtype=bool)
    observedMask = np.asarray(arrays["targetObservedMask"][row], dtype=bool)
    observed = np.where(observedMask, arrays["targetObserved"][row], np.nan)
    field = test["fields"].iloc[int(arrays["fieldIndex"][row])]
    info = dict(
        row=row, fieldId=str(field.fieldId), pixelId=int(arrays["pixelId"][row]),
        growingSeason=int(field.growingSeason), validDecoderReferences=int(observedMask.sum()),
        reconstructedEncoderBins=int(reconstructed.sum()), primarySeed=int(primarySeed),
        selectionRule=SELECTION_RULE if requestedRow is None else "explicit Test row",
        requestedRow=None if requestedRow is None else int(requestedRow),
        codeSha256=comparison.sha256File(Path(__file__)),
        yLimits=[0, 1], timeAxis="weekly bin with DAS boundaries on the upper axis",
    )
    # Keep the original visual conventions used throughout Module 3.
    info["outsideDisplayRange"] = {}
    binsEnc = np.arange(9)
    binsDec = np.arange(9, 21)
    xJoin = np.r_[binsEnc[-1], binsDec]
    todosBins = np.r_[binsEnc, binsDec]
    lw, ms = visualization.LW, visualization.MS
    handles = [
        Line2D([0], [0], color="tab:blue", ls="--", marker="o",
               ms=ms + 1, lw=lw, label="Encoder"),
        Line2D([0], [0], color="tab:green", ls="-", marker="o",
               ms=ms + 1, lw=lw, label="Observed"),
        Line2D([0], [0], color="tab:red", ls="--", marker="o",
               ms=ms + 1, lw=lw, label="Predicted"),
        Line2D([0], [0], marker="o", color="tab:gray", markersize=ms + 3,
               lw=0, label="Interpolated"),
    ]
    fig, axes = plt.subplots(
        2, 2, figsize=visualization.FIG_SIZE,
        constrained_layout=True, sharex=True, sharey=True,
    )
    try:
        for i, (model, ax) in enumerate(zip(comparison.EXPERIMENTS, axes.flat)):
            fila, col = divmod(i, 2)
            path = registry.loc[
                registry.model.eq(model) & registry.seed.eq(primarySeed), "predictionPath"
            ].item()
            values = np.load(path, mmap_mode="r", allow_pickle=False)[row]
            info["outsideDisplayRange"][model] = int(((values < 0) | (values > 1)).sum())

            ax.plot(binsEnc, encoder, color="tab:blue", ls="--",
                    marker="o", ms=ms, lw=lw)
            if reconstructed.any():
                ax.scatter(binsEnc[reconstructed], encoder[reconstructed],
                           marker="o", color="tab:gray", s=15, zorder=4)
            # The common encoder endpoint joins the decoder curves visually;
            # missing Test references remain gaps rather than interpolated data.
            ax.plot(xJoin, np.r_[encoder[-1], observed], color="tab:green",
                    marker="o", ms=ms, lw=lw)
            ax.plot(xJoin, np.r_[encoder[-1], values], color="tab:red",
                    marker="o", ms=ms, lw=lw, ls="--")
            ax.axvline(binsEnc[-1], color="black", ls=":", lw=1, alpha=0.5)

            ax.tick_params(labelsize=visualization.FS_TICKS)
            ax.set_title(model, fontsize=visualization.FS_SUBPLOT)
            if fila == 1:
                ax.set_xlabel("Bin", fontsize=visualization.FS_AXIS)
            if col == 0:
                ax.set_ylabel("NDVI", fontsize=visualization.FS_AXIS)

            ax.set_xlim(-0.5, 20.5)
            ax.set_ylim(0, 1)
            ax.set_yticks(np.linspace(0, 1, 6))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.2f}"))
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))

            if model == "E1":
                ax.legend(handles=handles, fontsize=visualization.FS_LEGEND,
                          edgecolor="none", facecolor="white", framealpha=0.25)

            # Original upper axis: weekly bin boundaries expressed in DAS.
            ax2 = ax.twiny()
            ax2.set_xlim(ax.get_xlim())
            ticks_sup = np.r_[todosBins - 0.5, todosBins[-1] + 0.5]
            labels_sup = [str(b * 7) for b in todosBins] + [str((todosBins[-1] + 1) * 7)]
            ax2.set_xticks(ticks_sup)
            if fila == 0:
                ax2.set_xticklabels(labels_sup, fontsize=visualization.FS_TICKS - 1,
                                    rotation=45, ha="left")
                ax2.set_xlabel("DAS", fontsize=visualization.FS_AXIS)
            else:
                ax2.set_xticklabels([])
                ax2.set_xlabel("")
            ax2.tick_params(axis="x", length=4)
    except Exception:
        plt.close(fig)
        raise
    return fig, info


def pixelExample(test, registry, directory, fieldId, row=None, dpi=1300, primarySeed=42):
    fig, info = buildFigure(test, registry, fieldId, row, primarySeed)
    visualization.saveFigure(fig, directory, FIGURE_NAME, dpi)
    return info


def refreshExample(moduleDirectory, compactDirectory, fieldId=None, row=None):
    """Refresh only the illustrative plot and corresponding manifest entries."""
    moduleDirectory = Path(moduleDirectory)
    notebookDirectory = moduleDirectory / "3_6_Model_comparison"
    outputDirectory = notebookDirectory / "data"
    figureDirectory = notebookDirectory / "figures"
    protocol = comparison.readJson(outputDirectory / "comparisonProtocol.json")
    manifestPath = outputDirectory / "comparisonManifest.json"
    manifest = comparison.readJson(manifestPath)
    if manifest.get("status") != "complete" or manifest["comparisonProtocolSha256"] != comparison.canonicalDigest(protocol):
        raise ValueError("Complete the model comparison before refreshing its figure.")
    fieldId = str(protocol["exampleFieldId"] if fieldId is None else fieldId)
    seed = protocol["primarySeed"]
    paths = [figureDirectory / f"{FIGURE_NAME}.{ext}" for ext in ("png", "pdf")]
    previous = manifest.get("examplePixel", {})
    if (previous.get("fieldId") == fieldId and
        previous.get("requestedRow") == row and
        previous.get("primarySeed") == seed and
        previous.get("codeSha256") == comparison.sha256File(Path(__file__)) and
        all(p.is_file() and manifest["figureFiles"].get(str(p.relative_to(notebookDirectory))) ==
            comparison.sha256File(p) for p in paths)):
        return previous

    test = comparison.loadTest(compactDirectory)
    if (test["configurationSha256"] != protocol["testConfigurationSha256"] or
        test["hashes"] != protocol["testFileSha256"]):
        raise ValueError("Test inputs differ from the completed comparison.")
    registry, _, fingerprints = comparison.loadEvaluations(moduleDirectory, test)
    if any(protocol["sourceFingerprints"].get(k) != v for k, v in fingerprints.items()):
        raise ValueError("Evaluation artifacts differ from the completed comparison.")
    # Render both formats before replacing any published figure.
    with TemporaryDirectory(dir=figureDirectory) as tmp:
        info = pixelExample(test, registry, tmp, fieldId, row, protocol["figureDpi"], seed)
        for path in paths:
            (Path(tmp) / path.name).replace(path)
    manifest["examplePixel"] = info
    for path in paths:
        manifest["figureFiles"][str(path.relative_to(notebookDirectory))] = comparison.sha256File(path)
    temporaryManifest = manifestPath.with_suffix(".json.tmp")
    temporaryManifest.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporaryManifest.replace(manifestPath)
    return info
