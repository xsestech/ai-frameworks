import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from .data import Sample
from .experiment import VARIANTS


def plot_training(customers: Sample, sales: Sample) -> None:
    figure, (spend, volume) = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained")
    labels = ["Свежие", "Молочное", "Бакалея", "Заморозка", "Хозтовары", "Деликатесы"]
    for channel, name, color in [(0, "HoReCa", "#205c83"), (1, "Розница", "#cc6523")]:
        medians = np.median(customers.x[customers.y == channel], axis=0)
        spend.barh(
            np.arange(len(labels)) + 0.18 * (channel * 2 - 1),
            medians,
            0.35,
            label=name,
            color=color,
        )
    spend.set_yticks(range(len(labels)), labels)
    spend.set_xlabel("Медиана годовых расходов, ден. ед.")
    spend.legend(frameon=False)
    weeks = np.unique(sales.ids)
    averages = [sales.y[sales.ids == week].mean() for week in weeks]
    volume.plot(weeks, averages, color="#157664", linewidth=2)
    volume.set(xlabel="Неделя", ylabel="Средние продажи на товар, шт.")
    for axis in (spend, volume):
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
