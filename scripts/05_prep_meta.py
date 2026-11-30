import os
import numpy as np
import pandas as pd

ROOT = os.environ.get("MSC_PROJECT_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TAB = os.path.join(ROOT, "03_results", "tables")

groups = {
    "IFN": {
        "AD_24h": "de_GSE291956_INFy_24h_vs_DMEM.csv",
        "BMUC_24h": "de_GSE129165_IFNg_vs_resting.csv",
        "MSC_10h": "de_GSE348230_IFNg_stim_vs_naive.csv",
    },
    "TNF": {
        "BMUC_24h": "de_GSE129165_TNFa_vs_resting.csv",
        "MSC_TNF": "de_GSE284785_TNF_vs_NC.csv",
    },
}

for grp, files in groups.items():
    frames = []
    for study, f in files.items():
        d = pd.read_csv(os.path.join(TAB, f))[["gene", "logFC", "se"]].copy()
        d = d.replace([np.inf, -np.inf], np.nan).dropna()
        d = d[d["se"] > 0]
        d["study"] = study
        frames.append(d)
    common = set(frames[0]["gene"])
    for d in frames[1:]:
        common &= set(d["gene"])
    long = pd.concat(frames)
    long = long[long["gene"].isin(common)]
    out = os.path.join(TAB, f"meta_input_{grp}.csv")
    long.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"{grp}: {len(common)} 个基因进入 meta（{len(frames)} 个研究）-> {out}")
