#!/usr/bin/env python3
"""Exact CSV ledger v2: reversible prediction dictionaries and bit corrections.

The sealed v1 codec establishes the original CSV/decimal contracts. This codec
changes only their storage: unique binary64 columns, frozen low-rank factors and
affine coefficients serve as compression dictionaries. Every approximate base
is corrected in uint64 space before any value is emitted. No model is fitted,
retuned, rounded, or removed. All ten restored CSVs must match original SHA256.

Low-rank dictionary evaluation uses separately rounded, fixed-order multiply/add
operations. Its sigmoid predictor uses a fixed Taylor/range-reduction algorithm,
not BLAS or libm exp. It is a storage predictor, not a replacement scientific
prediction; both its bit fingerprint and the corrected column are checked.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import lzma
from pathlib import Path
import tempfile
import time

import numpy as np

import compact_evidence as v1
from compact_target_tables import encode_target_tables, decode_target_tables

FORMAT = "PARPi exact CSV ledger v2"
PREDICTOR = "separate_binary64_rank_loop_taylor18_v1"
IDENTITY = ["row_id", "pair_id", "hgnc_a", "hgnc_b", "group"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dump(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def safe_name(name):
    from pathlib import PurePosixPath
    p = PurePosixPath(name)
    if (not isinstance(name, str) or not p.parts or p.is_absolute()
            or "\\" in name or ":" in name or "\x00" in name
            or any(part in {"..", ".", ""} for part in p.parts) or p.as_posix() != name):
        raise ValueError("Unsafe ledger path: " + repr(name))
    return p


def zigzag(actual, reference):
    difference = np.subtract(actual, reference, dtype=np.uint64)
    return (difference << np.uint64(1)) ^ (difference.view("<i8") >> 63).view("<u8")


def unzigzag(encoded, reference):
    difference = ((encoded >> np.uint64(1)) ^
                  np.subtract(np.uint64(0), encoded & np.uint64(1), dtype=np.uint64))
    return np.add(reference, difference, dtype=np.uint64)


def sigmoid_fixed(value):
    """Deterministic binary64 approximation used only before exact correction."""
    value = np.asarray(value, dtype=np.float64)
    negative = np.maximum(-np.abs(value), -745.)
    exponent = np.rint(negative * float.fromhex("0x1.71547652b82fep+0")).astype(np.int32)
    reduced = np.subtract(negative, np.multiply(exponent, float.fromhex("0x1.62e42fefa39efp-1")))
    reduced = np.subtract(reduced, np.multiply(exponent, float.fromhex("0x1.abc9e3b39803fp-56")))
    factorial, coefficients = 1, []
    for order in range(19):
        if order:
            factorial *= order
        coefficients.append(1. / factorial)
    polynomial = np.full_like(reduced, coefficients[-1])
    for coefficient in reversed(coefficients[:-1]):
        polynomial = np.add(np.multiply(polynomial, reduced), coefficient)
    with np.errstate(under="ignore"):
        exponential = np.ldexp(polynomial, exponent)
    denominator = np.add(1., exponential)
    return np.where(value >= 0, np.divide(1., denominator), np.divide(exponential, denominator))


def lowrank_predictor(coefficients, first, second, link):
    forward, reverse = np.zeros(len(first)), np.zeros(len(first))
    for rank in range(coefficients["F"].shape[0]):
        forward = np.add(forward, np.multiply(coefficients["F"][rank, first], coefficients["H"][rank, second]))
        reverse = np.add(reverse, np.multiply(coefficients["F"][rank, second], coefficients["H"][rank, first]))
    if "row_bias" in coefficients:
        forward = np.add(np.add(forward, coefficients["row_bias"][first]), coefficients["col_bias"][second])
        reverse = np.add(np.add(reverse, coefficients["row_bias"][second]), coefficients["col_bias"][first])
    if link == "sigmoid_half":
        forward = sigmoid_fixed(np.multiply(.5, forward))
        reverse = sigmoid_fixed(np.multiply(.5, reverse))
    elif link != "identity":
        raise ValueError("Unsupported storage-predictor link")
    scale, center = float(coefficients["scale"]), float(coefficients["center"])
    forward = np.add(np.multiply(forward, scale), center)
    reverse = np.add(np.multiply(reverse, scale), center)
    return np.divide(np.add(forward, reverse), 2.)


def code_hashes():
    directory = Path(__file__).resolve().parent
    return {"code/" + name: sha(directory / name)
            for name in ("compact_evidence_v2.py", "compact_evidence.py", "compact_target_tables.py")}


def decode_v1_nodes(metadata, stream):
    decoded, nodes, known, labels = [], [], {}, {}
    for file_index, job in enumerate(metadata["prediction_files"]):
        year, rep = job["constants"]["batch"], job["constants"]["input_rep"]
        previous, models = np.zeros(job["rows_per_model"], dtype="<u8"), []
        for model_index, specification in enumerate(job["models"]):
            if "alias" in specification:
                file_id, model_id = specification["alias"]
                values = decoded[file_id][model_id] if file_id < len(decoded) else models[model_id]
            else:
                start, size = specification["offset"], specification["length"]
                values = v1.unshuffle(stream[start:start + size], job["rows_per_model"]) ^ previous
            if digest(values.tobytes()) != specification["numeric_sha256"]:
                raise ValueError("Original v1 numeric contract changed")
            models.append(values)
            previous = values
            key = (year, specification["numeric_sha256"])
            if key not in known:
                known[key] = len(nodes)
                nodes.append({"batch": year, "bits": values, "labels": []})
            node_id = known[key]
            label = (year, rep, specification["name"])
            nodes[node_id]["labels"].append(label)
            labels[label] = node_id
            replacement = {"name": specification["name"], "numeric_sha256": specification["numeric_sha256"], "node_id": node_id}
            if "decimal_exceptions" in specification:
                replacement["decimal_exceptions"] = specification["decimal_exceptions"]
            job["models"][model_index] = replacement
        decoded.append(models)
    return nodes, labels


def pair_indices(metadata, year, gene_order):
    mapping = {gene: index for index, gene in enumerate(gene_order)}
    rows = metadata["identities"][year]
    first = np.array([mapping[metadata["genes"][row[1]]] for row in rows], dtype=np.int64)
    second = np.array([mapping[metadata["genes"][row[2]]] for row in rows], dtype=np.int64)
    return first, second


def verify_frozen_source(root, seal, job, relative, cache):
    completion_name = f"results/{job}/completion.json"
    if job not in cache:
        expected = seal["files"][completion_name]
        expected = expected if isinstance(expected, str) else expected["sha256"]
        if sha(root / completion_name) != expected:
            raise ValueError("Frozen completion changed: " + completion_name)
        cache[job] = json.loads((root / completion_name).read_text())
    completion = cache[job]
    hashes = completion["outputs_sha256"] if "outputs_sha256" in completion else completion["files"]
    path = root / "results" / job / relative
    if sha(path) != hashes[relative]:
        raise ValueError("Frozen compression dictionary changed: " + str(path))
    return path


def pack(root, output):
    started = time.monotonic()
    root, output = root.resolve(), output.resolve()
    if output.exists() and any(output.iterdir()):
        raise ValueError("Use an empty v2 output directory")
    output.mkdir(parents=True, exist_ok=True)
    sources = code_hashes()
    seal = json.loads((root / "predictions_frozen.json").read_text())
    expected_v1 = seal["files"]["code/compact_evidence.py"]
    expected_v1 = expected_v1 if isinstance(expected_v1, str) else expected_v1["sha256"]
    if expected_v1 != sources["code/compact_evidence.py"]:
        raise ValueError("Original v1 codec differs from the scientific prediction seal")
    with tempfile.TemporaryDirectory(prefix="parpi_exact_v1_", dir=output.parent) as temporary:
        old = Path(temporary)
        v1.pack(root, old)
        metadata = json.loads(lzma.decompress((old / "metadata.json.xz").read_bytes()))
        original_stream = lzma.decompress((old / "predictions.bin.xz").read_bytes())
        nodes, labels = decode_v1_nodes(metadata, original_stream)
    records = [{"id": index, "batch": node["batch"], "count": int(len(node["bits"])),
                "numeric_sha256": digest(node["bits"].tobytes())} for index, node in enumerate(nodes)]
    streams, offset, plain, dictionary_nodes, completions = [], 0, [], [], {}
    metadata["gene_orders"] = {}

    def append_bits(bits):
        nonlocal offset
        bits = np.asarray(bits, dtype="<u8")
        payload = v1.shuffle(bits.reshape(-1))
        record = {"offset": offset, "bytes": len(payload), "count": int(bits.size),
                  "shape": list(bits.shape), "bits_sha256": digest(bits.tobytes())}
        streams.append(payload)
        offset += len(payload)
        return record

    def correction(actual, baseline):
        candidates = [("xor", actual ^ baseline), ("uint64_delta_zigzag", zigzag(actual, baseline))]
        kind, encoded = min(candidates, key=lambda pair: (len(lzma.compress(v1.shuffle(pair[1]), preset=3)), pair[0]))
        restored = encoded ^ baseline if kind == "xor" else unzigzag(encoded, baseline)
        if not np.array_equal(restored, actual):
            raise ValueError("Storage correction is not reversible")
        return {"kind": kind, "payload": append_bits(encoded)}

    for index, node in enumerate(nodes):
        external = next((label for label in node["labels"] if label[2].startswith(("EMF_b_", "KEMF_b_", "NGMC_"))), None)
        affine = next((label for label in node["labels"] if label[2] == "calibrated_natural"), None)
        record = records[index]
        if external:
            year, rep, name = external
            job = f"external_converged_{year}_D{rep}_Y{3-int(rep)}"
            coefficient_path = verify_frozen_source(root, seal, job, "models/" + name + ".npz", completions)
            order_path = verify_frozen_source(root, seal, job, "preprocessing/train_plus_development.npz", completions)
            diagnostic_path = verify_frozen_source(root, seal, job, "models/" + name + ".json", completions)
            diagnostic = json.loads(diagnostic_path.read_text())
            with np.load(coefficient_path, allow_pickle=False) as values:
                names = ["F", "H", "center", "scale"] + (["row_bias", "col_bias"] if "row_bias" in values.files else [])
                coefficients = {key: np.asarray(values[key], dtype="<f8").copy() for key in names}
            with np.load(order_path, allow_pickle=False) as values:
                gene_order = values["gene_ids"].astype(str).tolist()
            metadata["gene_orders"][job] = gene_order
            first, second = pair_indices(metadata, year, gene_order)
            link = diagnostic["link"]
            baseline = lowrank_predictor(coefficients, first, second, link)
            natural = labels[(year, rep, "natural")] if name.endswith("natural_transport_residual") else None
            if natural is not None:
                baseline = np.add(baseline, nodes[natural]["bits"].view("<f8"))
            arrays = {key: append_bits(coefficients[key].view("<u8")) for key in sorted(coefficients)}
            record.update(encoding="lowrank_dictionary", predictor=PREDICTOR, link=link,
                          arrays=arrays, gene_order_key=job, natural_node_id=natural,
                          source_coefficient_file=coefficient_path.relative_to(root).as_posix(),
                          source_coefficient_sha256=sha(coefficient_path),
                          source_gene_order_sha256=sha(order_path))
        elif affine:
            year, rep, name = affine
            job = f"kernel_{year}_D{rep}_Y{3-int(rep)}"
            source = verify_frozen_source(root, seal, job, "calibration.json", completions)
            parameters = json.loads(source.read_text())
            reference = labels[(year, rep, "natural")]
            coefficients = np.asarray([parameters["coefficient"], parameters["intercept"]], dtype="<f8")
            baseline = np.add(np.multiply(nodes[reference]["bits"].view("<f8"), coefficients[0]), coefficients[1])
            record.update(encoding="affine_dictionary", reference=reference,
                          coefficients=append_bits(coefficients.view("<u8")),
                          source_coefficient_file=source.relative_to(root).as_posix(), source_coefficient_sha256=sha(source))
        else:
            plain.append(index)
            continue
        bits = np.asarray(baseline, dtype="<f8").view("<u8")
        record["predictor_sha256"] = digest(bits.tobytes())
        record["correction"] = correction(node["bits"], bits)
        dictionary_nodes.append(index)

    # Acyclic, per-batch reference trees; all choices affect storage only.
    plain_order, cost_cache = [], {}
    for year in sorted(metadata["identities"]):
        remaining = [index for index in plain if nodes[index]["batch"] == year]
        decoded = []
        while remaining:
            best = None
            for index in remaining:
                actual = nodes[index]["bits"]
                for reference in [None, *decoded]:
                    baseline = np.zeros_like(actual) if reference is None else nodes[reference]["bits"]
                    for kind in ("xor", "uint64_delta_zigzag"):
                        cache_key = (index, reference, kind)
                        if cache_key not in cost_cache:
                            encoded = actual ^ baseline if kind == "xor" else zigzag(actual, baseline)
                            cost_cache[cache_key] = len(lzma.compress(v1.shuffle(encoded), preset=1))
                        choice = (cost_cache[cache_key], index, -1 if reference is None else reference, kind)
                        if best is None or choice < best:
                            best = choice
            _, index, reference, kind = best
            reference = None if reference == -1 else reference
            actual = nodes[index]["bits"]
            baseline = np.zeros_like(actual) if reference is None else nodes[reference]["bits"]
            encoded = actual ^ baseline if kind == "xor" else zigzag(actual, baseline)
            records[index].update(encoding="reference", reference=reference,
                                  correction={"kind": kind, "payload": append_bits(encoded)})
            decoded.append(index)
            plain_order.append(index)
            remaining.remove(index)
    payload = b"".join(streams)
    metadata.update(format=FORMAT, numeric_nodes=records, decode_order=plain_order + dictionary_nodes,
                    payload_uncompressed_bytes=len(payload), payload_uncompressed_sha256=digest(payload),
                    compression_scope="Exact binary64/CSV serialization only; coefficient and arithmetic approximations are corrected before output")
    encode_target_tables(metadata)
    (output / "predictions.bin.xz").write_bytes(lzma.compress(payload, preset=9 | lzma.PRESET_EXTREME))
    (output / "metadata.json.xz").write_bytes(lzma.compress(json.dumps(metadata, ensure_ascii=False, separators=(",", ":")).encode(), preset=9 | lzma.PRESET_EXTREME))
    if code_hashes() != sources:
        raise ValueError("Codec implementation changed during encoding")
    manifest = {"format": FORMAT, "decoder": "code/compact_evidence_v2.py", "codec_sources": sources,
                "prediction_rows": metadata["total_prediction_rows"], "prediction_files": 8,
                "models_per_job": 14, "jobs": 4, "unique_numeric_columns": len(nodes),
                "lowrank_dictionary_columns": sum(record["encoding"] == "lowrank_dictionary" for record in records),
                "affine_dictionary_columns": sum(record["encoding"] == "affine_dictionary" for record in records),
                "precision": "Exact original ten CSV byte streams and binary64 values; all groups, models, directions and rows retained",
                "predictor": PREDICTOR,
                "files": {path.name: {"bytes": path.stat().st_size, "sha256": sha(path)} for path in sorted(output.glob("*.xz"))}}
    dump(output / "manifest.json", manifest)
    print(json.dumps({"event": "v2_pack_complete", "xz_bytes": sum(v["bytes"] for v in manifest["files"].values()),
                      "prediction_rows": manifest["prediction_rows"], "seconds": time.monotonic() - started}), flush=True)
    return manifest


def restore(capsule, output):
    capsule, output = capsule.resolve(), output.resolve()
    manifest = json.loads((capsule / "manifest.json").read_text())
    if manifest["format"] != FORMAT or manifest["codec_sources"] != code_hashes():
        raise ValueError("v2 decoder or its exact helper sources differ from the release")
    if set(manifest["files"]) != {"predictions.bin.xz", "metadata.json.xz"}:
        raise ValueError("Unexpected v2 streams")
    for name, specification in manifest["files"].items():
        if (capsule / name).stat().st_size != specification["bytes"] or sha(capsule / name) != specification["sha256"]:
            raise ValueError("Compressed stream changed: " + name)
    metadata = json.loads(lzma.decompress((capsule / "metadata.json.xz").read_bytes()))
    payload = lzma.decompress((capsule / "predictions.bin.xz").read_bytes())
    if (metadata["format"] != FORMAT or len(payload) != metadata["payload_uncompressed_bytes"]
            or digest(payload) != metadata["payload_uncompressed_sha256"]):
        raise ValueError("Uncompressed payload changed")

    def read_bits(specification):
        start, size, count = specification["offset"], specification["bytes"], specification["count"]
        if start < 0 or size != 8 * count or start + size > len(payload):
            raise ValueError("Invalid numeric-block extent")
        values = v1.unshuffle(payload[start:start + size], count)
        if digest(values.tobytes()) != specification["bits_sha256"]:
            raise ValueError("Numeric storage block changed")
        return values.reshape(specification["shape"])

    records = metadata["numeric_nodes"]
    if sorted(metadata["decode_order"]) != list(range(len(records))):
        raise ValueError("Numeric decode order omits or repeats a column")
    decoded = {}
    for index in metadata["decode_order"]:
        record = records[index]
        if record["id"] != index:
            raise ValueError("Numeric-node indexing changed")
        encoding = record["encoding"]
        if encoding == "reference":
            reference = record["reference"]
            baseline = np.zeros(record["count"], dtype="<u8") if reference is None else decoded[reference]
        elif encoding == "affine_dictionary":
            parameters = read_bits(record["coefficients"]).view("<f8")
            baseline = np.add(np.multiply(decoded[record["reference"]].view("<f8"), parameters[0]), parameters[1]).view("<u8")
        elif encoding == "lowrank_dictionary":
            if record["predictor"] != PREDICTOR:
                raise ValueError("Unknown arithmetic storage predictor")
            coefficients = {key: read_bits(spec).view("<f8") for key, spec in record["arrays"].items()}
            first, second = pair_indices(metadata, record["batch"], metadata["gene_orders"][record["gene_order_key"]])
            values = lowrank_predictor(coefficients, first, second, record["link"])
            if record["natural_node_id"] is not None:
                values = np.add(values, decoded[record["natural_node_id"]].view("<f8"))
            baseline = np.asarray(values, dtype="<f8").view("<u8")
        else:
            raise ValueError("Unknown numeric encoding")
        if encoding != "reference" and digest(baseline.tobytes()) != record["predictor_sha256"]:
            raise ValueError("Arithmetic predictor differs on this platform; refusing inexact reconstruction")
        correction = record["correction"]
        bits = read_bits(correction["payload"]).reshape(-1)
        if correction["kind"] == "xor":
            values = bits ^ baseline
        elif correction["kind"] == "uint64_delta_zigzag":
            values = unzigzag(bits, baseline)
        else:
            raise ValueError("Unknown reversible bit correction")
        if len(values) != record["count"] or digest(values.tobytes()) != record["numeric_sha256"]:
            raise ValueError("Corrected binary64 column is not exact")
        decoded[index] = values

    checks = {}

    def write_checked(name, data):
        relative = safe_name(name)
        expected = metadata["files"][name]
        if len(data) != expected["bytes"] or digest(data) != expected["sha256"]:
            raise ValueError("Original CSV byte reconstruction failed: " + name)
        path = output.joinpath(*relative.parts)
        if not path.resolve().is_relative_to(output) or path.exists():
            raise ValueError("Refusing to overwrite or escape the restoration directory: " + name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        checks[name] = expected

    for job in metadata["prediction_files"]:
        year = job["constants"]["batch"]
        identities = []
        for row_id, first, second, group in metadata["identities"][year]:
            first, second = metadata["genes"][first], metadata["genes"][second]
            identities.append(dict(zip(IDENTITY, [str(row_id), first + "|" + second, first, second, metadata["groups"][group]])))
        text = io.StringIO(newline="")
        writer = csv.DictWriter(text, fieldnames=job["fields"], lineterminator=job["newline"])
        writer.writeheader()
        for specification in job["models"]:
            bits = decoded[specification["node_id"]]
            if digest(bits.tobytes()) != specification["numeric_sha256"] or len(bits) != len(identities):
                raise ValueError("Model column identity contract changed")
            exceptions = specification.get("decimal_exceptions", {})
            for row, (identity, value) in enumerate(zip(identities, bits.view("<f8"))):
                writer.writerow({**identity, **job["constants"], "model": specification["name"],
                                 "prediction": exceptions.get(str(row), repr(float(value)))})
        write_checked(job["path"], text.getvalue().encode())
    decode_target_tables(metadata)
    for name, text in metadata["target_files"].items():
        write_checked(name, text.encode())
    if len(checks) != 10 or set(checks) != set(metadata["files"]):
        raise ValueError("Exactly eight prediction and two target CSVs must be restored")
    audit = {"status": "PASS", "mode": "lossless released-evidence restoration, not a new fit", "format": FORMAT,
             "prediction_rows": metadata["total_prediction_rows"], "original_seal_sha256": metadata["seal_sha256"],
             "exact_files": checks, "all_numeric_columns_bit_exact": True,
             "all_arithmetic_predictor_fingerprints_exact": True, "codec_sources": manifest["codec_sources"]}
    dump(output / "compact_restoration_audit.json", audit)
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    encoder = sub.add_parser("pack")
    encoder.add_argument("--root", type=Path, required=True)
    encoder.add_argument("--output", type=Path, required=True)
    decoder = sub.add_parser("restore")
    decoder.add_argument("--capsule", type=Path, required=True)
    decoder.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = pack(args.root, args.output) if args.command == "pack" else restore(args.capsule, args.output)
    print(json.dumps({key: value for key, value in result.items() if key not in {"files", "exact_files"}}, indent=2))


if __name__ == "__main__":
    main()
