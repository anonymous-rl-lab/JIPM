"""Fit a preregistered cross-source adjustment to Hsp12 paired readout contrasts."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "hsp_blind"
KEY = ["a", "b"]
TARGET = ["true_rate", "true_duration"]
SLOPES = np.array([0., .25, -.25, .5, -.5, 1., -1., 2., -2.])
TOL = 1e-12
sys.path.insert(0, str(BASE / "archive/scale"))
from paired_objectives import minimum_margin_line, learn_pair_count_gain


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fingerprint():
    raw = pd.read_csv(BASE / "input/phenotypes.csv").set_index(KEY)
    with np.load(BASE / "input/expression.npz", allow_pickle=False) as archive:
        index = pd.MultiIndex.from_arrays([archive["u"], archive["v"]], names=KEY)
        pos = index.get_indexer(raw.index)
        valid = pos >= 0
        raw = raw.loc[valid]
        xp, xpr = archive["xp"][pos[valid]], archive["xpr"][pos[valid]]
    np.testing.assert_allclose(xp[:, 1:], xpr[:, 1:])
    np.testing.assert_allclose(xp[:, 0], -xpr[:, 0])
    e = (xp[:, 0] - xpr[:, 0]) / 2
    s_a, s_b, ab = np.log(raw[["s_a_kcl", "s_b_kcl", "d_kcl"]].to_numpy()).T
    def calculate(e, a, b):
        single = (a - b) / 2
        proximity = (np.abs(ab - b) - np.abs(ab - a)) / 2
        concordance = np.sign(single * proximity)
        return np.column_stack((e, single, proximity, e * concordance)), concordance
    original, h = calculate(e, s_a, s_b)
    reversed_, flipped_h = calculate(-e, s_b, s_a)
    np.testing.assert_array_equal(h, flipped_h)
    np.testing.assert_allclose(original, -reversed_, atol=1e-14)
    out = pd.DataFrame(original, columns=["e","l","p","eh"], index=raw.index)
    out["h"] = h
    return out


def signed_score(common, contrast):
    return np.stack([common + contrast, common - contrast], axis=-1)


def choose(inner, truth, g, tr_feats, query, test_feats):
    ur, vr = inner.T
    # Odd coordinates have origin fixed by swap. Centring would spoil equivariance.
    design = np.column_stack([tr_feats[:, :3], vr])
    projection, _, rank, _ = np.linalg.lstsq(design, tr_feats[:, 3], rcond=None)
    residual = tr_feats[:, 3] - design @ projection
    residual_rms = np.sqrt(np.mean(residual ** 2))
    unit = np.sqrt(np.mean(ur ** 2)) / residual_rms if residual_rms >= 1e-10 else 0.
    input_delta = residual * unit
    test_x = (test_feats[3] - np.r_[test_feats[:3],query[1]] @ projection) * unit
    curves = signed_score(ur[None, :], g*vr[None, :] + SLOPES[:, None]*input_delta)
    correct = np.all(curves * truth[None, :, :] > TOL, axis=-1)
    stable = truth[:, 0] == truth[:, 1]
    stable_harms = (correct[0] & stable & ~correct).sum(axis=1)
    switch_hits = correct[:, ~stable].sum(axis=1)
    allowed = (stable_harms == 0) & (switch_hits > switch_hits[0])
    allowed[0] = True
    i = min(np.flatnonzero(allowed), key=lambda j: (-correct[j].sum(), abs(SLOPES[j]), j))
    slope = SLOPES[i]
    def outer_scores(uv, signed_delta):
        return signed_score(uv[0], g * uv[1] + slope * signed_delta)
    pred = outer_scores(query,test_x)
    swapped = outer_scores(-query,-test_x)
    delta = float(np.max(np.abs(pred + swapped)))
    assert delta < 1e-12
    return pred, dict(beta=float(slope), corr_rms=float(residual_rms), correction_scale=float(unit),
                      projection_rank=int(rank), projection_e=float(projection[0]),
                      projection_l=float(projection[1]), projection_p=float(projection[2]),
                      projection_v=float(projection[3]), eligible_nonzero=int(allowed[1:].sum()),
                      residual_corr_max_scaled=float(np.max(np.abs(design.T @ residual))/len(ur)),
                      inner_99_switch=int(switch_hits[0]),inner_new_switch=int(switch_hits[i]),
                      inner_99_stable=int(correct[0,stable].sum()),inner_new_stable=int(correct[i,stable].sum()),
                      inner_loss_of_previous_stable=int(stable_harms[i]),inner_switch=int((~stable).sum()),
                      inner_stable=int(stable.sum()),test_conditional_contrast=float(test_x),
                      swap_error=delta), (correct[0],correct[i],input_delta)


def halves(endpoints):
    return np.stack([endpoints.mean(axis=-1),
                    (endpoints[..., 0] - endpoints[..., 1]) / 2], axis=-1)


def fit_all():
    src = BASE / "results/rebuilt"
    # Discard all archived true endpoints and fitted global gains from outer queries.
    outer = pd.read_csv(src / "pairs.csv", usecols=KEY+["model", "rate_base", "duration_base","train_rows"])
    outer = outer[outer.model.eq("A")].set_index(KEY)
    inner = pd.read_csv(src / "calibration.csv.gz")
    inner = inner[inner.model.eq("A")]
    phen = fingerprint()
    # Use keys only for audit of allowed supervision in each cross-fitted base.
    all_keys=pd.read_csv(BASE/"input/practice_labels.csv",usecols=KEY)
    vocab=np.unique(all_keys[KEY].to_numpy().ravel())
    to_ix={k:i for i,k in enumerate(vocab)}
    inc=(all_keys.a.to_numpy()[:,None]==vocab)|(all_keys.b.to_numpy()[:,None]==vocab)
    dualset=set(outer.index)
    scores=[]; traces=[]; exclusions=set()
    for key,frame in inner.groupby(KEY,sort=True):
        idx=pd.MultiIndex.from_arrays([frame.inner_a, frame.inner_b],names=KEY)
        assert set(idx)=={pair for pair in dualset if set(key).isdisjoint(pair)}
        outer_row=outer.loc[key]
        assert int(outer_row.train_rows)==int((~inc[:,[to_ix[k] for k in key]].any(axis=1)).sum())
        for pair,count in zip(idx,frame.train_rows):
            excluded=tuple(sorted((*key,*pair)))
            assert len(set(excluded))==4
            exclusions.add(excluded)
            assert (~inc[:,[to_ix[k] for k in excluded]].any(axis=1)).sum()==count
        base=halves(outer_row[["rate_base","duration_base"]].to_numpy(float))
        truth=frame[TARGET].to_numpy()
        base_in=halves(frame[["rate_score","duration_score"]].to_numpy())
        gain=learn_pair_count_gain(*minimum_margin_line(frame))
        coords=["e","l","p","eh"]
        pred, details, trace=choose(base_in,truth,gain,phen.loc[idx,coords].to_numpy(),
                                     base,phen.loc[key,coords].to_numpy(float))
        common, contrast=base
        scores.append(dict(a=key[0], b=key[1], rate_score=pred[0], duration_score=pred[1],
                           baseline_rate=common+gain*contrast,baseline_duration=common-gain*contrast,
                           u=common,raw_v=contrast,g=gain,e=phen.loc[key,"e"],h=phen.loc[key,"h"],
                           inner_pairs=len(frame),fit_rows=int(outer_row.train_rows),**details))
        traces.append(pd.DataFrame(dict(a=key[0],b=key[1],inner_a=idx.get_level_values("a"),
                    inner_b=idx.get_level_values("b"),four_gene_train_rows=frame.train_rows.to_numpy(),
                    rate_base=frame.rate_score.to_numpy(),duration_base=frame.duration_score.to_numpy(),
                    inner_stable=truth[:,0]==truth[:,1],inner_99_hit=trace[0],
                    inner_new_hit=trace[1],expr_phen_residual=trace[2])))
    assert len(scores)==144 and len(exclusions)==9206
    return pd.DataFrame(scores),pd.concat(traces,ignore_index=True)


def main():
    out=HERE/"results";out.mkdir(exist_ok=True)
    protocol_hash=sha(HERE/"PROTOCOL.md")
    assert protocol_hash==(HERE/"PROTOCOL.sha256").read_text().split()[0]
    pred,trace=fit_all()
    pred.to_csv(out/"frozen_scores.csv",index=False,float_format="%.17g")
    # Focal outcomes are joined only after producing and materializing all 144 predictions.
    ref=pd.read_csv(BASE/"results/rebuilt/paired_objective_pairs.csv").query("model=='A' and objective=='pair_count'")
    archive=pd.read_csv(BASE/"results/rebuilt/pairs.csv").query("model=='A'")
    joined=pred.merge(archive[KEY+["a_name","b_name",*TARGET]],on=KEY,validate="one_to_one")
    check=joined.merge(ref[KEY+["rate_score","duration_score"]],on=KEY,suffixes=('','_99'),validate="one_to_one")
    maxerr=float(np.max(np.abs(check[["baseline_rate","baseline_duration"]].to_numpy()-
                               check[["rate_score_99","duration_score_99"]].to_numpy())))
    assert maxerr < 1e-10
    y=joined[TARGET].to_numpy()
    joined["true_switch"]=y[:,0]!=y[:,1]
    joined["baseline_hit"]=(y*joined[["baseline_rate","baseline_duration"]].to_numpy()>TOL).all(axis=1)
    joined["new_hit"]=(y*joined[["rate_score","duration_score"]].to_numpy()>TOL).all(axis=1)
    joined["change"]=joined.new_hit.astype(int)-joined.baseline_hit.astype(int)
    def subgroup(f):
        return dict(n=len(f),baseline=int(f.baseline_hit.sum()),candidate=int(f.new_hit.sum()),
                    retained=int((f.new_hit & f.baseline_hit).sum()),fixed=int((f.change>0).sum()),
                    lost=int((f.change<0).sum()))
    summary=dict(protocol_sha256=protocol_hash,raw_four_gene_fits=9206,raw_four_gene_rows=len(trace),
                 outer_scores_sha256=sha(out/"frozen_scores.csv"),
                 four_gene_score_source_sha256=sha(BASE/"results/rebuilt/calibration.csv.gz"),
                 historic_reference_max_error=maxerr,beta_zero=int((joined.beta==0).sum()),
                 beta_distribution=joined.beta.value_counts().sort_index().to_dict(),
                 range_inner_pairs=[int(joined.inner_pairs.min()),int(joined.inner_pairs.max())],
                 range_fit_rows=[int(joined.fit_rows.min()),int(joined.fit_rows.max())],
                 max_swap_error=float(joined.swap_error.max()),
                 max_abs_empirical_crossmoment=float(joined.residual_corr_max_scaled.max()),
                 all=subgroup(joined),switch=subgroup(joined[joined.true_switch]),stable=subgroup(joined[~joined.true_switch]))
    assert summary['all']['baseline']==99
    joined.to_csv(out/"pair_predictions.csv",index=False,float_format="%.17g")
    changes=joined[joined.change.ne(0)]
    changes.to_csv(out/"changed_pairs.csv",index=False,float_format="%.17g")
    trace.to_csv(out/"inner_audit.csv.gz",index=False,float_format="%.17g",compression={'method':'gzip','mtime':0})
    (out/"summary.json").write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=="__main__":
    main()
