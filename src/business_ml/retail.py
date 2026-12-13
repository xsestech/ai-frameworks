from hashlib import sha256
from io import BytesIO
from pathlib import Path
from urllib.request import urlretrieve
from zipfile import ZipFile

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ORDERS = ROOT / "data/classification/online_retail_ii.csv"
URL = "https://archive.ics.uci.edu/static/public/502/online+retail+ii.zip"
WORKBOOK_SHA256 = "bcbe73b35f5b7babf197fb0cb983a11f5d9ff929078d4aa53d171b1f2df2e980"


def aggregate_orders(lines: pd.DataFrame) -> pd.DataFrame:
    keep = (
        lines["Customer ID"].notna()
        & ~lines["Invoice"].astype(str).str.upper().str.startswith("C")
        & lines["StockCode"].astype(str).str.match(r"^\d{5}")
        & (lines["Quantity"] > 0)
        & (lines["Price"] > 0)
    )
    items = lines.loc[keep].copy()
    items["amount"] = items["Quantity"] * items["Price"]
    items["customer"] = items["Customer ID"].astype(int)
    items["date"] = items["InvoiceDate"].dt.normalize()
    orders = items.groupby(["customer", "date", "Invoice"], as_index=False).agg(
        amount=("amount", "sum"), units=("Quantity", "sum"), products=("StockCode", "nunique")
    )
    return orders.drop(columns="Invoice")


def prepare_orders() -> None:
    cache = ROOT / ".cache"
    cache.mkdir(exist_ok=True)
    archive = cache / "retail.zip"
    if not archive.exists():
        urlretrieve(URL, archive)
    with ZipFile(archive) as source:
        workbook = source.read("online_retail_II.xlsx")
    if sha256(workbook).hexdigest() != WORKBOOK_SHA256:
        raise ValueError("Контрольная сумма Online Retail II изменилась")
    batches = []
    with pd.ExcelFile(BytesIO(workbook), engine="calamine") as excel:
        for year in [2009, 2010]:
            lines = excel.parse(f"Year {year}-{year + 1}")
            dates = lines["InvoiceDate"]
            period = (dates >= f"{year}-12-01") & (dates < f"{year + 1}-12-01")
            batches.append(aggregate_orders(lines.loc[period]))
    orders = pd.concat(batches, ignore_index=True)
    ORDERS.parent.mkdir(parents=True, exist_ok=True)
    orders.to_csv(ORDERS, index=False, float_format="%.3f")


if __name__ == "__main__":
    prepare_orders()
