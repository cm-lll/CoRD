"""Link the appendix to the exact reports used for the four main tables."""
from io import BytesIO
from zipfile import ZipFile

import numpy as np
import pandas as pd


def read(folder, archive, item):
    with ZipFile(folder / "frozen" / "archives" / ("CoRD-" + archive + ".zip")) as z:
        root = "CoRD-typedPGD" if archive == "typedPGD-same-draws" else "CoRD-frequency-replay"
        return pd.read_csv(BytesIO(z.read(root + "/expected/" + item)), compression="gzip")


def verify(folder, appendix):
    key = ["series", "tag", "trial", "control"]
    reports = read(folder, "typedPGD-same-draws", "reports.csv.gz")
    joint = read(folder, "frequency-replay", "flat_rows.csv.gz")
    merged = reports.merge(joint, on=key, validate="one_to_one")
    assert len(merged) == len(reports) == 4158

    panel = pd.read_csv(appendix / "observations/main.csv", float_precision="round_trip")
    index = ["bank", "block", "tag", "trial", "family", "i"]
    src = merged.loc[merged.control == "real", panel.columns].set_index(index).sort_index()
    panel = panel.set_index(index).sort_index()
    assert src.index.is_unique and len(src) == 1008
    pd.testing.assert_frame_equal(src, panel, atol=1e-12, rtol=1e-11)
    print("All 1,008 natural reports match the appendix records.")

    control = merged[merged.control == "groups"]
    assert len(control) == 1008 and control.C.eq(0.0).all()
    values = control[["C_flat", "cordC"]].abs()
    datasets = values.groupby([control.bank, control.block]).mean().groupby(level=0).mean()
    flat, cord = datasets.mean()
    reduction = 100 * (flat - cord) / flat
    assert round(reduction) == 62
    assert (datasets.cordC < datasets.C_flat).sum() == 6
    np.testing.assert_allclose([flat, cord], [0.000126211102449, 0.0000475154921292],
                               atol=1e-13, rtol=1e-10)
    print(f"Groups only, C. Joint {flat:.7f}, CoRD {cord:.7f} bits. "
          f"CoRD reduced the false contribution by {reduction:.2f}%.")
