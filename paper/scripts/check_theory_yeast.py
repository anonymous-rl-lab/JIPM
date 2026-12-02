"""Check the reported numerical contrasts in Figures 1–3 against their source tables."""
from pathlib import Path

import numpy as np
import pandas as pd

from v52_sources import byte_source_paths

SOURCES = byte_source_paths()


def read(name):
    return pd.read_csv(SOURCES[Path("SourceData/Figures1-3/source") / (name + ".csv")])


pairs = read("exchange_example")
matched_sum = pairs.P_1 * pairs.D_1 + pairs.P_2 * pairs.D_2
assert matched_sum.tolist() == [2, 2, -2]

b1 = read("population_risks").set_index("scenario").loc["B1"]
np.testing.assert_allclose((b1.p_bayes + b1.joint_bayes) / 2, b1.additive_risk_floor)
fits = read("formal_models").query("scenario=='B1' and family=='joint'")
assert len(fits) == 9 and fits.groupby("level").size().eq(3).all()
assert fits.n.eq(4096).all()
upper = fits.joint_B1_certified_upper.max()
assert abs((b1.additive_risk_floor - upper)*100 - 6.8275) < 0.0001
assert (fits.joint_B1_certified_upper >= fits.errors / fits.n).all()
expanded = read("Dplus_error_counts").groupby("model")[["wrong","n"]].sum()
assert expanded.n.eq(12288).all()
assert expanded.wrong.to_dict() == {"D_A_match":3762, "D_joint":725, "Dplus_A_match":0, "Dplus_joint":0}

for name,target in [("All orders",.18950437318),("Annotated orders",.14965986395)]:
    rows = read("four_refits").set_index(["panel","condition"]).loc[name]
    effect = rows.with_metadata_auc - rows.without_metadata_auc
    np.testing.assert_allclose(effect["With expression"] - effect["Without expression"], target)
m = read("annotated_margins")
assert [(m[k] > 0).sum() for k in ["Additive","JIPM","Product"]] == [16,20,21]
repair = m[(m.Additive < 0) & (m.JIPM > 0)]
assert set(zip(repair.a,repair.b)) == {("ANP1","MNN2"),("ALG6","ALG5"),("ALG12","ALG9"),("ALG6","ALG9")}
assert len(m[(m.Additive > 0) & (m.JIPM <= 0)]) == 0
ch = read("alg6_alg5_channels")
np.testing.assert_allclose(ch.expression + ch.phenotype,ch.total,atol=1e-12)
assert abs(ch.phenotype.iloc[0] - ch.phenotype.iloc[1]) < 1e-12
assert ch.total.iloc[0] < 0 < ch.total.iloc[1]
groups = read("layout_concordance").query("scope=='different_pairs_same_layout'").set_index("panel")
for key,want in [("Jonikas_annotated",[152,20,-20]),("Biochemical47",[1202,0,0])]:
    assert groups.loc[key,["n_comparisons","with_expression_net","without_expression_net"]].tolist() == want
auroc = read("jonikas_representation").set_index("model")
assert auroc.ordered_records.eq(168).all() and auroc.positive_records.eq(21).all()
for name, expected in [("Matched additive", [.827664, .585358]), ("JIPM", [.881114, .866213])]:
    np.testing.assert_allclose(auroc.loc[name, ["original_full_score_auroc", "expanded_full_score_auroc"]], expected, rtol=0, atol=1e-12)
assert (ch.expression > 0).all()
np.testing.assert_allclose(ch.expression.round(4), [.2099, .4189])
np.testing.assert_allclose(ch.total.round(4), [-.0488, .1601])
annotated = read("four_refits").query("panel == 'Annotated orders'").set_index("condition")
assert annotated.loc["With expression", ["without_metadata_correct", "with_metadata_correct"]].tolist() == [18,21]
assert annotated.loc["Without expression", ["without_metadata_correct", "with_metadata_correct"]].tolist() == [16,15]
print("Figures 1–3 source checks passed.")
