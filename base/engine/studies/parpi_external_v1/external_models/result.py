"""Small immutable prediction container and strict observed-data boundary."""

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping, Any
import hashlib
import json
import numpy as np
from scipy.special import expit


def readonly_array(value):
    result = np.array(value, dtype=np.float64, copy=True)
    result.setflags(write=False)
    return result


def training_matrix(value, observed_mask=None):
    """Return only observed entries; reject inconsistent unordered-pair masks.

    Optional explicit masks make it possible to prove that hidden backing-array
    values never affect normalization, fitting, or hashing. NumPy MaskedArray
    masks are also honored. All pairs must be either observed in both matrix
    orientations or hidden in both. The diagonal must be hidden.
    """
    if np.ma.isMaskedArray(value):
        base_mask = ~np.ma.getmaskarray(value)
        raw = np.asarray(value.data, dtype=np.float64)
    else:
        raw = np.asarray(value, dtype=np.float64)
        base_mask = ~np.isnan(raw)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError("Training matrix must be square.")
    if observed_mask is not None:
        mask = np.asarray(observed_mask, dtype=bool)
        if mask.shape != raw.shape:
            raise ValueError("Observed mask has the wrong shape.")
        mask = mask & base_mask
    else:
        mask = base_mask
    if not np.array_equal(mask, mask.T):
        raise ValueError("Hold out both orientations of every unordered pair.")
    if np.any(np.diag(mask)):
        raise ValueError("The diagonal must be unobserved (NaN or masked).")
    if not np.any(mask):
        raise ValueError("Training matrix contains no observed pair.")
    values = raw[mask]
    if not np.all(np.isfinite(values)):
        raise ValueError("Observed entries must be finite.")
    clean = np.full(raw.shape, np.nan, dtype=np.float64)
    clean[mask] = values
    if not np.allclose(clean[mask], clean.T[mask], rtol=1e-12, atol=1e-12):
        raise ValueError("Observed values must agree across pair orientations.")
    digest = hashlib.sha256()
    digest.update(np.asarray(raw.shape, dtype="<i8").tobytes())
    digest.update(mask.astype(np.uint8).tobytes())
    digest.update(np.asarray(values, dtype="<f8").tobytes())
    return clean, mask.copy(), digest.hexdigest()


@dataclass(frozen=True)
class FrozenMatrixCompletion:
    """Frozen coefficients; matrix values are model predictions even on train."""
    imputed: np.ndarray
    coefficients: Mapping[str, np.ndarray]
    diagnostics: Mapping[str, Any]

    @classmethod
    def create(cls, coefficients, diagnostics):
        coeff = MappingProxyType({k: readonly_array(v) for k, v in coefficients.items()})
        diag = MappingProxyType(dict(diagnostics))
        temporary = cls(np.empty((0, 0)), coeff, diag)
        return cls(readonly_array(temporary.predict_matrix()), coeff, diag)

    def predict_matrix(self):
        c = self.coefficients
        latent = c["F"].T @ c["H"]
        if "row_bias" in c:
            latent = latent + c["row_bias"][:, None] + c["col_bias"][None, :]
        if self.diagnostics["link"] == "sigmoid_half":
            latent = expit(0.5 * latent)
        prediction = latent * float(c["scale"]) + float(c["center"])
        return (prediction + prediction.T) / 2.0

    def save(self, prefix):
        """Write compressed coefficients and a JSON diagnostic record."""
        from pathlib import Path
        prefix = Path(prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(str(prefix) + ".npz", **self.coefficients)
        Path(str(prefix) + ".json").write_text(
            json.dumps(dict(self.diagnostics), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    @classmethod
    def load(cls, prefix):
        from pathlib import Path
        prefix = Path(prefix)
        with np.load(str(prefix) + ".npz", allow_pickle=False) as f:
            coefficients = {k: np.array(f[k], copy=True) for k in f.files}
        diagnostics = json.loads(Path(str(prefix) + ".json").read_text(encoding="utf-8"))
        return cls.create(coefficients, diagnostics)
