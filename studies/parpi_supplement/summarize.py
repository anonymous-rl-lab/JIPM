"""Count nominations, paired gains/losses and reachable first-place opportunities."""
import argparse
import csv
import gzip
import io
from pathlib import Path


def read_ledger(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        by_method = {}
        for row in csv.DictReader(handle):
            by_method.setdefault(row["method"], []).append(row)
    return by_method


def flag(row, field):
    value = row[field]
    if value not in ("True", "False"):
        raise ValueError(f"{field} has unexpected value {value!r}")
    return value == "True"


def count(rows, field):
    return sum(flag(row, field) for row in rows)


def summarize(ledger):
    models = read_ledger(ledger)
    primary = models["listwise_disagree"]
    references = [("partner_single", primary, "single"), ("equal_rank", primary, "equal"),
                  ("original_pair", primary, "base")]
    methods = references + [(method, models[method], "selected") for method in sorted(models)]
    result = []
    for method, rows, prefix in methods:
        cross = {y: [r for r in rows if r["scope"] == "cross" and r["source_year"] == y]
                 for y in ("2022", "2023")}
        within = [r for r in rows if r["scope"] == "within"]
        if [len(cross["2022"]), len(cross["2023"]), len(within)] != [291, 291, 1174]:
            raise ValueError(f"Incomplete fixed pool for {method}")
        exact = prefix + "_exact"
        recovered = sum(flag(r, "original_188") and flag(r, exact) for r in within)
        lost = sum(flag(r, "base_exact") and not flag(r, exact) for r in within)
        row = {"method": method, "cross_2022_to_2023_strong_of_291": count(cross["2022"], prefix + "_hit"),
               "cross_2023_to_2022_strong_of_291": count(cross["2023"], prefix + "_hit"),
               "within_strong_of_1174": count(within, prefix + "_hit"),
               "within_first_of_1174": count(within, exact), "first_recovered_of_188": recovered,
               "first_recovered_of_153": sum(flag(r, "original_153") and flag(r, exact) for r in within),
               "first_lost_from_908": lost}
        if row["within_first_of_1174"] != 908 + recovered - lost:
            raise ValueError(f"Paired counts do not close for {method}")
        result.append(row)
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, result[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(result)
    return buffer.getvalue().encode("utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table = summarize(args.ledger)
    if args.reference and table != args.reference.read_bytes():
        raise ValueError("Merged rankings differ from the release summary.")
    args.out.write_bytes(table)
    print(f"Saved {args.out}")
