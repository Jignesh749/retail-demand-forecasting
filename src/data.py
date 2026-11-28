"""Two real monthly retail series.

- us_retail: U.S. Census total retail sales, $M, Jan 1992 - May 2016
- pharmacy: Australian anti-diabetic drug sales (pharmacy scripts), $M, Jul 1991 - Jun 2008
"""
from pathlib import Path
from urllib.request import urlretrieve

import pandas as pd

SOURCES = {
    "us_retail": ("https://raw.githubusercontent.com/facebook/prophet/main/examples/example_retail_sales.csv", "ds", "y"),
    "pharmacy": ("https://raw.githubusercontent.com/selva86/datasets/master/a10.csv", "date", "value"),
}
DATA_DIR = Path(__file__).resolve().parents[1] / "data"


def load_series(name: str) -> pd.Series:
    url, date_col, val_col = SOURCES[name]
    path = DATA_DIR / f"{name}.csv"
    if not path.exists():
        DATA_DIR.mkdir(exist_ok=True)
        urlretrieve(url, path)
    df = pd.read_csv(path, parse_dates=[date_col])
    s = df.set_index(date_col)[val_col].astype(float)
    s.index = pd.DatetimeIndex(s.index).to_period("M").to_timestamp()
    s.name = name
    return s.asfreq("MS")
