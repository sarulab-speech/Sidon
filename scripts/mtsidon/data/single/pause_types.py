"""The pause settings of a chunk of one speaker's speech ("types"), drawn from pause_types.json.

Every chunk of the eight corpora is rendered with one type, which says how its speech is cut and spaced:

* unit_gap_s: the pause that separates two speech units (0.2, 0.3, 0.45, 0.6 or 1.0 s);
* inner_pause_s: the longest pause kept inside a read utterance (none, 0.3 or 0.15 s);
* max_unit_s: the longest unit (15, 6 or 3 s; longer speech runs are split where the speech dips);
* pause_s: a quantile table of the pause between two units, exponential with mean pause_mean_s, of which a share
  lapse_p is replaced by lapses of 2-15 s (log-uniform).

The types come from a turn-taking model of conversations. A one-speaker record uses only the four values above, so
pause_types.json holds only what their draw needs: the listed types (pause_types.json "types", with weights), the
share of types drawn from the broad ranges below instead (broad_share), and three reference profiles of event
probabilities. The profiles and the values marked "not used" below do not enter a one-speaker record. They are
drawn all the same, because every draw moves the generator: leaving one out would change every later draw of the
chunk, and with it the samples.

  from single import pause_types
  table = pause_types.load()
  conv = pause_types.draw_type(rng, table)   # {"params", "unit_gap_s", "inner_pause_s", "max_unit_s", "pause_s"}
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TABLE = Path(__file__).resolve().with_name("pause_types.json")
KAPPA = 10.0  # concentration around a reference profile (not used by one-speaker records)
PAUSE_MEAN_S = (0.1, 4.0)
FTO_MEAN_S = (0.05, 3.0)  # a second gap, not used with one speaker (its table is built and dropped, see build)
LAPSE_P = (0.0, 0.5)
LAPSE_S = (2.0, 15.0)
RATE_ZERO = 0.15  # not used; it decides how many values are drawn
UNIT_GAPS_S = (0.2, 0.3, 0.45, 0.6, 1.0)
INNER_PAUSES_S = (None, 0.3, 0.15)  # None keeps a read utterance's own pauses
MAX_UNITS_S = (15.0, 6.0, 3.0)
FIELDS = ("pause_mean_s", "fto_mean_s", "lapse_p", "unit_gap_s", "inner_pause_s", "max_unit_s")


def load(path: Path = TABLE) -> dict:
    table = json.loads(Path(path).read_text())
    sizes = {len(values) for values in table["types"].values()}
    if len(sizes) != 1 or set(table["types"]) != {*FIELDS, "weight"}:
        raise ValueError(f"{path}: the columns of \"types\" must be {FIELDS} and weight, of one length")
    return table


def gap_table(mean: float, lapse_p: float, rng: np.random.Generator) -> dict:
    """A 1,001-point quantile table of exponential(mean) gaps, a share lapse_p of them replaced by lapses."""
    values = rng.exponential(mean, 20000)
    lapse = rng.random(20000) < lapse_p
    values[lapse] = np.exp(rng.uniform(np.log(LAPSE_S[0]), np.log(LAPSE_S[1]), int(lapse.sum())))
    return {"n": 0, "q": [round(float(v), 6) for v in np.quantile(values, np.linspace(0, 1, 1001))]}


def log_uniform(rng: np.random.Generator, bounds: tuple[float, float]) -> float:
    return float(np.exp(rng.uniform(np.log(bounds[0]), np.log(bounds[1]))))


def broad_params(rng: np.random.Generator, table: dict) -> dict:
    """One type from the broad ranges. The draws are those of the full conversation type, in its order; a value
    that a one-speaker record does not use is drawn and dropped."""
    profiles = table["profiles"]
    name = sorted(profiles)[int(rng.integers(len(profiles)))]
    base = np.array(profiles[name], np.float64)
    rng.dirichlet(KAPPA * base / base.sum())  # not used
    rng.random(3)  # not used
    if not rng.random() < RATE_ZERO:
        rng.random()  # not used
    pause_mean_s = log_uniform(rng, PAUSE_MEAN_S)
    fto_mean_s = log_uniform(rng, FTO_MEAN_S)
    rng.random(2)  # not used
    if not rng.random() < RATE_ZERO:
        rng.random()  # not used
    rng.random()  # not used
    lapse_p = float(rng.uniform(*LAPSE_P))
    return {"pause_mean_s": pause_mean_s, "fto_mean_s": fto_mean_s, "lapse_p": lapse_p,
            "unit_gap_s": float(UNIT_GAPS_S[int(rng.integers(len(UNIT_GAPS_S)))]),
            "inner_pause_s": INNER_PAUSES_S[int(rng.integers(len(INNER_PAUSES_S)))],
            "max_unit_s": float(MAX_UNITS_S[int(rng.integers(len(MAX_UNITS_S)))])}


def build(params: dict, rng: np.random.Generator) -> dict:
    """The type as the planner uses it. The second table has no use with one speaker; it is built because its
    20,000 draws come before the chunk's next draw."""
    pause = gap_table(params["pause_mean_s"], params["lapse_p"], rng)
    gap_table(params["fto_mean_s"], params["lapse_p"], rng)
    return {"params": params, "unit_gap_s": params["unit_gap_s"], "inner_pause_s": params["inner_pause_s"],
            "max_unit_s": params["max_unit_s"], "pause_s": pause}


def draw_type(rng: np.random.Generator, table: dict) -> dict:
    """A listed type by its weight, or with probability broad_share a broad one; params["source"] says which."""
    types = table["types"]
    count = len(types["weight"])
    if not count or rng.random() < table["broad_share"]:
        return build(dict(broad_params(rng, table), source="broad"), rng)
    w = np.asarray(types["weight"], np.float64)
    pick = int(rng.choice(count, p=w / w.sum()))
    return build({**{field: types[field][pick] for field in FIELDS}, "source": "calibrated"}, rng)
