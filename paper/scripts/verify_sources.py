"""Check core manuscript quantities against archived source data (no model fitting)."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v52_sources import byte_source_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent.parent, help="paper directory within the extracted code release")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.workspace.resolve()
    used = set()
    checked = []
    files = byte_source_paths(root)
    figdata = Path("SourceData/Figures4-6/data")

    def source(name):
        path = files[Path(name)]
        used.add(path)
        return pd.read_csv(path, float_precision="round_trip")

    def verify(label, value, expected, tolerance=0):
        if not np.isclose(value, expected, atol=tolerance, rtol=0):
            raise ValueError((label, value, expected, tolerance))
        checked.append((label, float(value), float(expected), tolerance))

    def rounded(label, actual, quoted, decimals):
        verify(label, actual, quoted, 0.5*10**(-decimals)+1e-13)

    h = Path("SourceData/Figures1-3/source")
    risk = source(h/"population_risks.csv").set_index("scenario").loc["B1"]
    certified = source(h/"formal_models.csv").dropna(subset=["joint_B1_certified_upper"])
    limit = certified.joint_B1_certified_upper.max()
    verify("Finite B1 certified joint fits", len(certified), 9)
    verify("B1 sharp additive floor equals mean of single and joint optimal risks", risk.additive_risk_floor,
           (risk.p_bayes+risk.joint_bayes)/2, 1e-14)
    rounded("B1 additive lower bound", risk.additive_risk_floor, 0.163612, 6)
    rounded("B1 worst joint certified upper bound", limit, 0.095337, 6)
    rounded("B1 minimum certified gap (percentage points)", 100*(risk.additive_risk_floor-limit), 6.8275, 4)
    dp = source(h/"Dplus_error_counts.csv").groupby("model").sum(numeric_only=True)
    for key, wrong in {"D_A_match":3762,"D_joint":725,"Dplus_A_match":0,"Dplus_joint":0}.items():
        verify("Simulation test rows, "+key, dp.at[key,"n"], 12288)
        verify("Simulation errors, "+key, dp.at[key,"wrong"], wrong)

    yeast = h
    p = source(yeast/"annotated_margins.csv")
    for key, val in [("JIPM",20),("Additive",16),("Product",21)]:
        verify("Jonikas correct "+key, p[key].gt(0).sum(), val)
    verify("Jonikas gains from additive", (p.Additive.le(0)&p.JIPM.gt(0)).sum(),4)
    verify("Jonikas losses from additive", (p.Additive.gt(0)&p.JIPM.le(0)).sum(),0)
    four = source(yeast/"four_refits.csv")
    for n, ref in [(168,0.1895),(42,0.14966)]:
        s = four[four.orders.eq(n)].set_index("condition")
        diff = s.with_metadata_auc - s.without_metadata_auc
        rounded(f"Jonikas difference in directional AUROC gains over {n} records",diff["With expression"]-diff["Without expression"],ref,4 if n==168 else 5)
    for x in source(yeast/"alg6_alg5_channels.csv").itertuples():
        verify("ALG6-ALG5 channel additivity "+x.background, x.expression+x.phenotype,x.total,1e-12)
    f = source(figdata/"fong_scorecard.csv").set_index("reference")
    f = f.loc[f.candidate.eq("vr_primary")]
    for model, count in [("tm_legacy_simple", 133), ("end_all_best", 164)]:
        verify("Fong replicated switches "+model, f.at[model, "switch_reference_correct"], count)
    verify("Fong replicated switches vr_primary", f.at["tm_legacy_simple", "switch_candidate_correct"], 164)
    factors = source("SourceData/Audit/Fong_pair_ledger.csv.gz").query("stratum=='switch'")
    verify("Fong switch denominator",len(factors),326)
    for group, expected in [("parent_order",80),("midpoint_side",155),("factor_differs_by_repeat",91)]:
        verify("Switch factor "+group,factors.factor.eq(group).sum(),expected)
    modes=source(figdata/"nomination_rates.csv")
    for scope, other, repairs, losses in [("within_full","kpmf",22,4),("within_full","legacy",1,1),("within_common","partner_single",25,16)]:
        row=modes[(modes.scope==scope)&(modes.reference==other)].iloc[0]
        verify(f"Partner gains {scope}/{other}",row.repairs,repairs)
        verify(f"Partner losses {scope}/{other}",row.losses,losses)
    rep = source(h/"jonikas_representation.csv").set_index("model")
    for model, expected in [("JIPM", (0.8811, 0.8662)), ("Matched additive", (0.8277, 0.5854))]:
        for stem, target in zip(("original","expanded"), expected):
            rounded("Jonikas full-score "+model+" "+stem, rep.loc[model,stem+"_full_score_auroc"],target,4)
    for model, gains, harms in [("tm_legacy_simple",48,17), ("end_all_best",13,13)]:
        verify("Fong strict switch gains vs "+model, f.at[model,"switch_repaired"], gains)
        verify("Fong strict switch losses vs "+model, f.at[model,"switch_broken"], harms)
    common = modes.query("scope=='within_common' and reference=='partner_single'").iloc[0]
    for column, value in [("unified_hits_rate",94.91),("reference_hits_rate",94.14)]:
        rounded("PARPi strong hits in common pool "+column,100*common[column],value,2)
    verify("PARPi full-pool budget decisions", modes.query("scope=='within_full' and reference=='kpmf'").iloc[0].anchors, 1174)
    original = source(figdata/"atr_summary.csv").set_index(["input_rep","candidate","baseline"])
    for d, joint, shared in [(1,11.03,1.79),(2,12.93,1.39)]:
        for model, rival, target in [("PaD","additive",joint), ("pad_new","PaD",shared)]:
            row = original.loc[d,model,rival]
            rounded(f"Original ATR {d}, {model} vs {rival} as percent of its own comparator",
                    100*(1-row.candidate_mse/row.baseline_mse),target,2)
    comparisons = source(figdata/"parpi_contrasts.csv").query("group=='primary_pair_test'").set_index(["batch","direction","contrast"])
    for year, lowrank, ext12, ext21 in [(2022,2.86,8.99,8.28),(2023,3.17,7.69,7.21)]:
        for direction, label, target in [("mean_two_directions","full_vs_no_L",lowrank),
                                         ("D1_Y2","PaD_vs_K-PMF-b",ext12),("D2_Y1","PaD_vs_K-PMF-b",ext21)]:
            row = comparisons.loc[year,direction,label]
            rounded(f"PARPi {year} {direction} {label} percent of comparator MSE",
                    100*(1-row.candidate_mse/row.reference_mse),target,2)
    channels = source(yeast/"alg6_alg5_channels.csv")
    for i, (exp,other,total) in enumerate([(.2099,-.2588,-.0488),(.4189,-.2588,.1601)]):
        for col,num in [("expression",exp),("phenotype",other),("total",total)]:
            rounded(f"ALG6-ALG5 {channels.iloc[i].background} {col} rounded from full precision",channels.iloc[i][col],num,4)
    # Feature assignment and coverage are distinct axes in the matched query experiment.
    hold = root.parent/"studies/atr_parent_holdout/results/paired_effects.tsv"
    used.add(hold)
    tab = pd.read_csv(hold,sep="\t",float_precision="round_trip").set_index(["input_rep","coverage","component","contrast"])
    for d, slew in [(1,(2.58,.07,4.88,.002149,.003275)), (2,(4.30,.25,3.96,.003332,.004240))]:
        for comp,contrast,expect,lo_sign,hi_sign in [
                ("combination","correspondence_gain_real",slew[0],1,1),
                ("combination","correspondence_gain_permutation_mean",slew[1],-1,1),
                ("total","correspondence_gain_real",slew[2],-1,1)]:
            row=tab.loc[d,"unseen",comp,contrast]
            prefix=f"ATR unseen {d} {comp} {contrast}"
            rounded(prefix+" pct",row.relative_reduction_pct,expect,2)
            verify(prefix+" lower endpoint sign", np.sign(row.node_q025),lo_sign)
            verify(prefix+" upper endpoint sign", np.sign(row.node_q975),hi_sign)
        for coverage, target in [("unseen",slew[3]),("unseen_minus_seen",slew[4])]:
            row=tab.loc[d,coverage,"combination","real_minus_permuted_correspondence_gain"]
            prefix=f"ATR {coverage} {d} real-minus-permutation structure, combination"
            rounded(prefix+" absolute MSE",row.estimate,target,6)
            verify(prefix+" lower endpoint sign",np.sign(row.node_q025),-1 if d==2 and coverage=="unseen" else 1)
            verify(prefix+" upper endpoint sign",np.sign(row.node_q975),1)
    sealed = root.parent/"Diagnostics/sealed_inputs.npz"
    used.add(sealed)
    with np.load(sealed, allow_pickle=False) as archive:
        df = pd.DataFrame({k:archive[k] for k in ["input_rep","partition","observed","pred_sync","pred_ind","rms"]})
        for k in ["study", "pair_id"]:
            df[k] = archive[k+"_labels"][archive[k]]
    df = df.rename(columns={"pred_ind":"pred_independent","rms":"score"})
    atr = df[df.study.eq("ATR")]
    par = df[df.study.str.startswith("PARPi")].copy()
    par["year"] = par.study.str.extract(r"(\d{4})")[0].astype(int)
    par["rep"] = par.input_rep
    verify("ATR out-of-fold prediction rows",len(atr),63000)
    verify("PARPi scored pair-batch-direction rows",len(par),25488)
    cohorts = {year:set(rows.pair_id) for year,rows in par.groupby("year")}
    verify("PARPi test-pair overlap across years",len(cohorts[2022]&cohorts[2023]),6257)
    verify("PARPi test-pair union absent from ATR main panel",len(set.union(*cohorts.values())-set(atr.pair_id)),6310)
    risk = source(figdata/"mismatch.csv")
    components = source(figdata/"components.csv")
    correlation = source("SourceData/Diagnostics/archived_rank_correlations.csv")
    for var, ref in [("delta",0.503),("gain",0.109)]:
        value=correlation[(correlation.variable==var)&(correlation.source_rep==0)&(correlation.target_rep==0)&(~correlation.rank_gene_effects_removed)].iloc[0].r
        rounded("PARPi rank correlation between per-year averaged "+var,value,ref,3)
    cells=[("ATR",d,r) for d,r in atr.groupby("input_rep")]
    cells += [(f"PARPi {y}",d,r) for (y,d),r in par.groupby(["year","rep"])]
    fixture=[(4.40,39.34,2.40,.202,.000),(3.08,40.51,2.14,.227,.023),
             (.97,23.35,1.35,.223,.006),(2.28,31.85,2.91,.105,.029),
             (1.95,35.82,2.77,.180,-.006),(2.73,37.63,3.66,.171,-.014)]
    for (study,d,r),(pct,share,mismatch,rho_step,rho_gain) in zip(cells,fixture,strict=True):
        prefix=f"{study} repeat {d}"
        delta=r.pred_sync-r.pred_independent
        e0=(r.observed-r.pred_independent)**2
        e1=(r.observed-r.pred_sync)**2
        gain=e0-e1
        residual=r.observed-r.pred_independent
        verify(prefix+" exact gain identity largest disagreement",((2*residual*delta-delta**2)-gain).abs().max(),0,1e-12)
        reduce=100*(1-e1.mean()/e0.mean())
        rounded(prefix+" relative MSE reduction",reduce,pct,2)
        c=components[(components.panel==study)&(components.input_rep==d)].iloc[0]
        verify(prefix+" error reduction from archived pair scores",gain.mean(),c.total_gain,1e-14)
        verify(prefix+" sum of parent and pair projection",c.parent_gain+c.combination_gain,c.total_gain,1e-13)
        rounded(prefix+" percent gain in pair residual",100*c.combination_gain/c.total_gain,share,2)
        cross=risk[(risk.study==study)&(risk.input_rep==d)].iloc[0]
        verify(prefix+" paired-input MSE in crossed audit",cross.f_mse,e1.mean(),1e-13)
        rounded(prefix+" imposed break-even percent",100*(cross.independent_mse-cross.f_mse)/(cross.g_mse-cross.f_mse),mismatch,2)
        v = r.assign(absdelta=delta.abs(),actual_gain=gain).groupby("pair_id")[["score","absdelta","actual_gain"]].mean()
        s = v.corr(method="spearman")
        rounded(prefix+" rank correlation kernel RMS versus movement",s.at["score","absdelta"],rho_step,3)
        rounded(prefix+" rank correlation kernel RMS versus benefit",s.at["score","actual_gain"],rho_gain,3)
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"source_checks.tsv").open("w") as f:
        writer=csv.writer(f,delimiter="\t")
        writer.writerow(["quantity","recomputed","reference","absolute_tolerance"])
        writer.writerows(checked)
    receipt={"checked_quantities":len(checked),"training_performed":False,"inputs":{str(p.relative_to(root.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(used)}}
    (args.output/"source_check_receipt.json").write_text(json.dumps(receipt,indent=2)+"\n")
    print(len(checked),"source checks passed")
if __name__=='__main__': main()
