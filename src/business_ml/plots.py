import matplotlib.pyplot as plt
import numpy as np

from .data import Sample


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
