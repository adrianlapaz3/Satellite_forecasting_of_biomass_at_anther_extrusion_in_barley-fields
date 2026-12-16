"""Descriptive diagnostics; never used to select models or change membership."""

import pandas as pd
import matplotlib.pyplot as plt


def summarizeAllocation(partitions):

    table = pd.crosstab(
        partitions.growingSeason,
        partitions.partition
    ).reindex(
        columns=["train", "validation", "test"],
        fill_value=0
    )

    table["total"] = table.sum(axis=1)

    table["validationFraction"] = (
        table.validation /
        (table.train + table.validation).replace(0, float("nan"))
    )

    return table


def summarizeAvailability(partitions, availability):

    merged = partitions[
        ["fieldId", "growingSeason", "partition"]
    ].merge(
        availability,
        on="fieldId",
        validate="one_to_one"
    )

    long = merged.melt(
        id_vars=["fieldId", "growingSeason", "partition"],
        var_name="dataset",
        value_name="status"
    )

    return (
        long.groupby(
            ["growingSeason", "partition", "dataset", "status"],
            observed=True
        )
        .size()
        .rename("numberOfFields")
        .reset_index()
    )


def summarizeOverlap(overlaps):

    return (
        overlaps.groupby(
            ["comparison", "growingSeason"],
            observed=True
        )
        .agg(
            numberOfFields=("fieldId", "size"),
            fieldsWithOverlap=("hasOverlap", "sum"),
            fieldsWithIdentityOverlap=("hasIdentityOverlap", "sum"),
            fieldsAbove10Percent=("overlapAbove10Percent", "sum"),
            fieldsAbove50Percent=("overlapAbove50Percent", "sum"),
            medianMaximumOverlap=("maximumOverlapFraction", "median"),
            medianUnionOverlap=("unionOverlapFraction", "median")
        )
        .reset_index()
    )


def plotPartitionCounts(partitions):

    counts = summarizeAllocation(partitions)[
        ["train", "validation", "test"]
    ]

    fig, ax = plt.subplots(figsize=(9, 4.5))

    counts.plot.bar(
        stacked=True,
        ax=ax,
        color=["#4477AA", "#EEAA44", "#228833"],
        width=0.72
    )

    ax.set(
        xlabel="Growing season",
        ylabel="Number of fields"
    )

    ax.tick_params(axis="x", rotation=0)

    ax.legend(
        ["Training", "Validation", "Testing"],
        title="Dataset subset",
        frameon=False
    )

    fig.tight_layout()

    return fig


def plotSpatialGroupSizes(groups):

    sizes = (
        groups.drop_duplicates("spatialGroupId")
        .spatialGroupSize
        .value_counts()
        .sort_index()
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))

    ax.bar(
        sizes.index,
        sizes.values,
        color="#4477AA"
    )

    ax.set(
        xlabel="Fields per spatial group",
        ylabel="Number of spatial groups (log scale)",
        yscale="log"
    )

    ax.set_xticks(sizes.index)

    fig.tight_layout()

    return fig


def plotTestSpatialOverlap(overlaps):

    data = overlaps.loc[
        overlaps.comparison == "developmentToTest"
    ]

    fig, ax = plt.subplots(figsize=(8, 4.5))

    for season, group in data.groupby("growingSeason"):

        fractions = (
            group.unionOverlapFraction
            .sort_values()
            .to_numpy()
        )

        cumulativeShare = (
            pd.RangeIndex(1, len(fractions) + 1).to_numpy()
            / len(fractions)
        ) * 100

        ax.step(
            fractions * 100,
            cumulativeShare,
            where="post",
            label=str(season)
        )

    ax.set(
        xlabel="Overlap with train/val area (%)",
        ylabel="Cumulative share of test fields (%)",
        xlim=(0, 100),
        ylim=(0, 100)
    )

    ax.legend(
        title="Growing season",
        frameon=False
    )

    fig.tight_layout()

    return fig
