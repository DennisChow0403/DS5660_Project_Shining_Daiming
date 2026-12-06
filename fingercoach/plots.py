"""Static figures for the report (matplotlib PNG)."""
import numpy as np

# Sequential blue ramp, light -> dark (validated reference palette); white is the surface, i.e. zero.
BLUE_RAMP = ("#ffffff", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e")
SURFACE, TEXT, TEXT_2, NEUTRAL = "#ffffff", "#191919", "#666666", "#e4e4e4"


def plot_confusion(report, path, label_above=0.02, title=None):
    """Errors of each signed letter: share of its occurrences read as each other letter, or deleted.

    The diagonal (read correctly) is neutral gray, so the color scale is spent on
    the errors; cells at or above `label_above` carry their percentage.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from .error_analysis import confusion_matrix

    shares, cols = confusion_matrix(report)
    rows = cols[:-1]
    errors = shares.copy()
    np.fill_diagonal(errors[:, :len(rows)], np.nan)
    vmax = max(float(np.nanmax(errors)), 1e-6)
    cmap = LinearSegmentedColormap.from_list("blue", BLUE_RAMP)
    cmap.set_bad(NEUTRAL)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    fig, ax = plt.subplots(figsize=(8.6, 8.2), dpi=200)
    fig.patch.set_facecolor(SURFACE)
    gap = 0.6  # space before the "deleted" column
    x = np.r_[np.arange(len(rows)), len(rows) + gap]
    for j, xj in enumerate(x):
        for i in range(len(rows)):
            v = errors[i, j]
            ax.add_patch(plt.Rectangle((xj - 0.5, i - 0.5), 1, 1, linewidth=1.2, edgecolor=SURFACE,
                                       facecolor=NEUTRAL if np.isnan(v) else cmap(v / vmax)))
            if not np.isnan(v) and v >= label_above:
                ax.text(xj, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="#ffffff" if v / vmax > 0.55 else TEXT)
    ax.set_xlim(-0.5, x[-1] + 0.5)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.set_xticks(x, [c.upper() for c in rows] + ["missed"], color=TEXT)
    ax.set_yticks(range(len(rows)), [c.upper() for c in rows], color=TEXT)
    ax.tick_params(length=0, labelsize=8)
    ax.xaxis.tick_top()
    ax.set_xlabel("Read as", color=TEXT_2, labelpad=8)
    ax.xaxis.set_label_position("top")
    ax.set_ylabel("Signed letter", color=TEXT_2)
    for side in ax.spines.values():
        side.set_visible(False)

    mappable = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 100 * vmax))
    bar = fig.colorbar(mappable, ax=ax, fraction=0.035, pad=0.02)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0, labelsize=8, colors=TEXT_2)
    bar.set_label("% of the signed letter's occurrences", color=TEXT_2)
    model = report.get("model", "")
    fig.suptitle(title or f"Which letters the recognizer confuses ({model})", x=0.06, ha="left",
                 color=TEXT, fontsize=12, fontweight="bold")
    clips = f"{report['clips']:,} clips, " if "clips" in report else ""
    fig.text(0.06, 0.935, f"{clips}{report['letters']:,} letters. "
             f"Gray diagonal: read correctly (macro-F1 {report['macro_f1']:.3f}). "
             f"Numbers: errors of {100 * label_above:.0f}% or more.", ha="left", color=TEXT_2, fontsize=8.5)
    fig.savefig(path, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
