"""Recompute CoRD matching, conditional ablations and the finite-sample check.
Usage: python check_sensitivity.py PATH_TO_CoRD_v2.3.0 [--out EMPTY_DIRECTORY]
Requires numpy and pandas as in the release. All inputs are read from the two
release archives. No model fits, access to raw graphs, or network calls.
"""
from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, permutations
from pathlib import Path
from zipfile import ZipFile
import gzip
import io
import json
import math

import numpy as np
import pandas as pd


def read_scores(root):
    with ZipFile(root / "review/CoRD-review-replay.zip") as z:
        package = z.read("frozen/archives/CoRD-frequency-replay.zip")
    with ZipFile(io.BytesIO(package)) as z:
        def read(filename):
            src = "CoRD-frequency-replay/expected/" + filename + ".csv.gz"
            return pd.read_csv(io.BytesIO(z.read(src)), compression="gzip",
                               float_precision="round_trip")
        raw, flat = read("reports"), read("flat_rows")
    cols = ["series", "tag", "trial", "control"]
    full = raw[raw.n == 24576].merge(flat, on=cols, validate="one_to_one")
    assert len(full) == len(flat)
    return raw, full


@lru_cache(maxsize=None)
def group(key):
    # Independently canonicalize each binary layer, including isolated nodes.
    types = key[:5]
    assert types == tuple(sorted(types))
    edges = list(combinations(range(5), 2))
    matrix = {edge: label for edge, label in zip(edges, key[5:])}
    labels = sorted(set(key[5:]) - {0})
    orders = [p for p in permutations(range(5)) if tuple(types[i] for i in p) == types]
    def permuted(layer, order):
        return tuple(matrix[tuple(sorted((order[i], order[j])))] == layer
                     for i,j in edges)
    return types, tuple((r, min(permuted(r, p) for p in orders)) for r in labels)


def law(z, name):
    table = json.loads(gzip.decompress(z.read("hist/" + name + ".gz")))
    size = sum(table.values())
    groups = defaultdict(dict)
    for s, n in table.items():
        key = tuple(int(t) for t in s.split(","))
        groups[group(key)][key] = n / size
    masses = {g: sum(vals.values()) for g, vals in groups.items()}
    conditionals = {g: {k: v/masses[g] for k,v in vals.items()}
                    for g,vals in groups.items()}
    return masses, conditionals


def js(p, q, prior):
    def part(a, b, weight):
        return sum(weight*v*math.log2(v/(weight*v+(1-weight)*b.get(k,0)))
                   for k,v in a.items())
    return part(p,q,prior) + part(q,p,1-prior)


def imdb(root, data):
    def overlap(*graphs):
        return {g:min(law[0][g] for law in graphs)
                for g in sorted(set.intersection(*(set(x[0]) for x in graphs)))}
    rows = []
    with ZipFile(root / "appendix/CoRD-appendix-evidence.zip") as z:
        for ref in range(1,7):
            real = law(z, "IMDB-{}-ref_0".format(ref))
            outputs = {"IMDB-{}-{}-{}".format(family,ref,j):
                       law(z,"IMDB-{}-{}-{}".format(family,ref,j))
                       for family in ("cp","bcm") for j in (0,1)}
            common = overlap(real,*outputs.values())
            for tag, output in outputs.items():
                pair = overlap(real,output)
                def matched(w):
                    return sum(v*js(real[1][g],output[1][g],0.5)
                               for g,v in w.items())/sum(w.values())
                natural = 0.
                for g in pair:
                    r,s = real[0][g],output[0][g]
                    natural += (r+s)*0.5*js(real[1][g],output[1][g],r/(r+s))
                pairwise = matched(pair)
                obs = data[data.tag==tag]
                assert len(obs)==3
                assert (obs.C-natural).abs().max()<1e-12
                assert (obs.M-pairwise).abs().max()<1e-12
                assert sum(pair.values())*pairwise <= natural + 1e-12
                rows.append(dict(reference=ref,model=tag.split("-")[1],tag=tag,
                                 natural=natural,pair=pairwise,common=matched(common),
                                 shared_mass=sum(common.values())))
    frames = pd.DataFrame(rows)
    means = frames.groupby(["reference","model"])[["natural","pair","common"]].mean().unstack()
    means.columns = ["_".join(x) for x in means.columns]
    means["mass"] = frames.groupby("reference").shared_mass.first()
    means = means[["mass","natural_cp","natural_bcm","pair_cp","pair_bcm","common_cp","common_bcm"]]
    for kind in ("natural","pair","common"):
        print("CP larger than BCM:",kind,int((means[kind+"_cp"]>means[kind+"_bcm"]).sum()),"/ 6")
    means.loc["Mean"] = means.mean()
    return means, frames


def violations(raw):
    table = []
    for n, data in raw.groupby("n"):
        assert len(data) == 1008 and data.M_new.notna().all()
        diff = data.rho * data.M_new - data.C_new
        table.append(dict(N=n,reports=len(data),exceed=int((diff>1e-12).sum()),
                          max_excess_bits=diff.max()))
    return pd.DataFrame(table).set_index("N")


def ablations(d):
    # Check the revised zero convention and the ordering with the same cap.
    a = d.C_raw.to_numpy()
    r0 = d.C_noise.to_numpy()
    base = d.C_base.to_numpy()
    cap = 1-d.B_new.to_numpy()
    lam = np.where(a<=r0,1.,r0/np.where(a>0,a,1.))
    val = np.clip(a-lam*r0-(1-lam)*base,0.,cap)
    assert np.max(abs(val-d.C_new))<1e-12
    assert (d.C_pooled<=d.C_new+1e-12).all()
    assert (d.C_new<=d.C_no_exposure+1e-12).all()
    assert (d.C_new<=d.C_unpooled+1e-12).all()
    orig = d[d.series=="archive"]
    main = orig[orig.family.isin(["cp","rescal","bcm","vae"])]
    g = main[main.control=="real"]
    controls = [("Same graph",orig[orig.family=="same"],126)]
    for k,name in [("groups","Groups only"),("weak","Weak alignment"),("align","Alignment")]:
        part = d[(d.control==k)&d.family.isin(["cp","rescal","bcm","vae"])]
        controls.append((name,part,1008))
    panels = [("Generated",g,1008),("References 5--6",g[g.block>=5],336),
              ("Fresh samples",d[(d.series=="fresh")&(d.control=="real")],1008)] + controls
    for name,k,num in [("GAE","gae",252),("Thresholded CP","threshold_cp",501),("HGEN","hgen",150)]:
        panels.append((name,orig[(orig.family==k)&(orig.control=="real")],num))
    rows = []
    for title,h,count in panels:
        assert len(h)==count, (title,len(h),count)
        cols = ["C_flat","C_pooled","C_unpooled","C_no_exposure","C_new"]
        reg = h.fit if title=="HGEN" else h.block
        err = h[cols].sub(h.C,axis=0).abs()*1e6
        values = err.groupby([h.bank,reg]).mean().groupby(level=0).mean().mean()
        rows.append({"setting":title,"reports":count,**values.to_dict()})
    return pd.DataFrame(rows).set_index("setting")


def run():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    raw, full=read_scores(args.repo)
    core=raw[(raw.series=="archive") & (raw.control=="real") &
             raw.family.isin(["cp","rescal","bcm","vae"])]
    summary, pieces=imdb(args.repo,core[core.n==24576])
    tables={"matches":summary, "ablation":ablations(full), "inequality":violations(core)}
    for key,table in tables.items():
        print(key)
        print(table.to_string(float_format=lambda x: format(x,'.9g')))
    if args.out:
        args.out.mkdir(parents=True,exist_ok=True)
        for key,table in tables.items():
            table.to_csv(args.out / (key+".csv"))
        pieces.to_csv(args.out/"matched_outputs.csv",index=False)


if __name__=="__main__":
    run()
