import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import Sample
from .experiment import VARIANTS


def plot_training(customers: Sample, sales: Sample) -> None:
    figure, (repeat, volume) = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    boundaries = [0, 30, 60, 90, 180, 275]
    labels = ["1–30", "31–60", "61–90", "91–180", "181–274"]
    recency = customers.x[:, 0]
    rates = [
        100 * customers.y[(recency > left) & (recency <= right)].mean()
        for left, right in zip(boundaries[:-1], boundaries[1:], strict=True)
    ]
    bars = repeat.bar(labels, rates, color="#205c83", width=0.7)
    repeat.bar_label(bars, fmt="%.1f%%", padding=3)
    repeat.set(
        xlabel="Дней с последней покупки", ylabel="Купили снова за 90 дней, %", ylim=(0, 100)
    )
    weeks = np.unique(sales.ids)
    averages = [sales.y[sales.ids == week].mean() for week in weeks]
    volume.plot(weeks, averages, color="#157664", linewidth=2)
    volume.set(xlabel="Неделя", ylabel="Средние продажи на товар, шт.")
    for axis in (repeat, volume):
        axis.spines[["top", "right"]].set_visible(False)
    plt.show()


def plot_comparison(classification: pd.DataFrame, regression: pd.DataFrame) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(11, 3.4), layout="constrained")
    palette = LinearSegmentedColormap.from_list("scores", ["#edf3f7", "#97d4c3", "#105c62"])
    for axis, frame, metric, title in zip(
        axes,
        [classification, regression],
        ["F1-macro", "MAE"],
        ["F1-macro · чем выше, тем лучше", "MAE, шт. · чем ниже, тем лучше"],
        strict=True,
    ):
        scores = frame[metric].unstack(sort=False)[VARIANTS]
        values = scores.to_numpy()
        intensity = values if metric == "F1-macro" else -values
        image = axis.imshow(intensity, cmap=palette, aspect="auto")
        for (row, column), value in np.ndenumerate(values):
            color = "white" if image.norm(intensity[row, column]) > 0.73 else "#102b36"
            axis.text(column, row, f"{value:.4f}", ha="center", va="center", color=color)
        axis.set_xticks(range(4), [name.replace(" · ", "\n") for name in VARIANTS])
        axis.set_yticks(range(len(scores)), scores.index if axis is axes[0] else [])
        axis.tick_params(length=0, pad=6)
        axis.spines[:].set_visible(False)
        axis.set_title(title, fontsize=11, pad=12)
    plt.show()
