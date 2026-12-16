"""Final evidence-anchor architecture, operating on prepared descriptors."""
from dataclasses import dataclass
import hashlib
import numpy as np
from sklearn.linear_model import LogisticRegression
from .fuzzy.fuzzifier import QuantileFuzzifier
from .fuzzy.ranking import rank_percentile, ordinal_ranks
from .fuzzy.schema import FEATURE_FIELDS
from .fuzzy.structural_line_features import STRUCTURAL_MODEL_FIELDS
from .fuzzy.v54_line_anchor import V54StructuralLineAnchor

def _matrix(x, width):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] != width or not np.isfinite(x).all():
        raise ValueError(f"Expected finite matrix with {width} columns")
    return x

_RULE_WEIGHTS = (1., .70, .65, .85, .55, .45, 1.15)
_CONSEQUENTS = (.96, .78, .74, .06, .38, .70, .02)


def rule_contributions(base, firing):
    """Signed effects in rule order. Their sum plus base recovers fuzzy risk."""
    b = np.asarray(base, dtype=float)
    a = np.asarray(firing, dtype=float)
    if a.shape != b.shape + (7,):
        raise ValueError("Expected seven rule activations per base score")
    weighted = a * _RULE_WEIGHTS
    return weighted * (_CONSEQUENTS - b[..., None]) / (.60 + weighted.sum(axis=-1, keepdims=True))


def primary_fuzzy_risk(base, file_risk, neighborhood, complexity, control,
                       suspicious, noncode):
    """Seven fixed rules on normalized [0,1] inputs; return risk and firings."""
    args = np.broadcast_arrays(*[np.asarray(a, dtype=float) for a in
        (base, file_risk, neighborhood, complexity, control, suspicious, noncode)])
    if any(not np.isfinite(a).all() or np.any((a < 0) | (a > 1)) for a in args):
        raise ValueError("Risk inputs must be finite and in [0,1]")
    b, v, n, c, h, s, z = args
    low = lambda x: np.clip((.5-x)/.3, 0, 1)
    mid = lambda x: np.clip(np.minimum((x-.2)/.3, (.8-x)/.3), 0, 1)
    high = lambda x: np.clip((x-.5)/.3, 0, 1)
    firing = np.stack([np.minimum(high(b), high(v)), np.minimum(mid(b), high(n)),
        np.minimum(np.minimum(mid(b), high(c)), h), np.minimum(low(b), low(v)),
        np.minimum(high(b), low(v)), np.minimum(mid(b), s), z], axis=-1)
    weighted = firing * _RULE_WEIGHTS
    risk = (.60*b + (weighted*_CONSEQUENTS).sum(axis=-1))/(.60+weighted.sum(axis=-1))
    return risk, firing

@dataclass
class FileAnchor:
    c_value: float
    blend: float
    random_state: int

    def fit(self, x, labels):
        self.fuzzifier = QuantileFuzzifier("quantile3", self.random_state).fit(
            x, [f"f{i}" for i in range(x.shape[1])], labels)
        expanded = self.fuzzifier.transform(x).reshape(len(x), -1)
        self.model = LogisticRegression(C=self.c_value, class_weight="balanced",
            max_iter=400, solver="liblinear", random_state=self.random_state).fit(expanded, labels)
        return self

    def predict(self, x, base):
        if not len(x): return np.empty(0)
        expanded = self.fuzzifier.transform(x).reshape(len(x), -1)
        learned = self.model.predict_proba(expanded)[:, 1]
        return np.clip((1-self.blend)*base + self.blend*learned, 0, 1)

def source_training_rows(pool, outer_target, width):
    """Exclude outer project in BOTH task roles before fitting memberships."""
    required = {"x", "labels", "source_projects", "target_projects"}
    if not required.issubset(pool): raise ValueError(f"Missing training fields: {required-set(pool)}")
    x = _matrix(pool["x"], width); y = np.asarray(pool["labels"])
    source = np.asarray(pool["source_projects"]).astype(str)
    target = np.asarray(pool["target_projects"]).astype(str)
    if any(a.shape != (len(x),) for a in (y, source, target)):
        raise ValueError("Training metadata must align with feature rows")
    if not np.isin(y, [0,1]).all(): raise ValueError("Labels must be binary")
    mask = (source != outer_target) & (target != outer_target)
    if set(np.unique(y[mask])) != {0,1}: raise ValueError("Source pool must contain both classes")
    return x[mask], y[mask].astype(np.int8), {"input_rows":len(x), "retained_rows":int(mask.sum()),
        "excluded_rows":int((~mask).sum()), "source_projects":sorted(set(source[mask])),
        "target_projects":sorted(set(target[mask]))}

class KFRank:
    """File discrimination/classification anchors and fixed line reinforcement."""
    method_id = "KFRank-evidence-anchor-v1"

    def fit(self, file_pool, line_pool, outer_target):
        if not str(outer_target): raise ValueError("outer_target is required")
        self.outer_target = str(outer_target)
        fx, fy, fa = source_training_rows(file_pool, self.outer_target, len(FEATURE_FIELDS))
        lx, ly, la = source_training_rows(line_pool, self.outer_target, len(STRUCTURAL_MODEL_FIELDS))
        self.risk_anchor = FileAnchor(.03, .30, 2001).fit(fx, fy)
        self.class_anchor = FileAnchor(.10, .50, 2002).fit(fx, fy)
        seed = int(hashlib.sha256(f"{self.outer_target}:101:repair".encode()).hexdigest()[:8],16)
        self.line_anchor = V54StructuralLineAnchor(seed).fit(lx, ly, STRUCTURAL_MODEL_FIELDS)
        self.fit_audit = {"outer_target":self.outer_target,"file":fa,"line":la,"line_seed":seed}
        return self

    def inspection_lists(self, inputs, base_line_scores):
        """Table 5 inspection order as row indices for one complete directed task.

        Pass every evaluated line, including lines screened out by both gates.
        Align the raw upstream scores with the rows of line_x.
        """
        initial = self.predict(inputs)
        refined = self.predict(inputs, gate="refined")
        owners = initial["line_file_indices"]
        names = initial["file_names"]
        base = np.asarray(inputs["file_base"], dtype=float)
        upstream = np.asarray(base_line_scores, dtype=float)
        if upstream.shape != owners.shape or not np.isfinite(upstream).all():
            raise ValueError("Expected one finite upstream score per evaluated line")
        counts = np.bincount(owners.astype(np.intp), minlength=len(names))
        if np.any(counts == 0):
            raise ValueError("Matched budgets require line inputs for all files")
        upstream_ranks = np.zeros(len(owners), dtype=np.int64)
        for f in np.flatnonzero(initial["line_gate"]):
            rows = np.flatnonzero(owners == f)
            upstream_ranks[rows] = ordinal_ranks(upstream[rows])
        orders = {"LineCodeGSeq": upstream_ranks, "initial": initial["line_ranks"],
                  "refined": refined["line_ranks"]}
        budget = min((len(owners) + 4) // 5, *(np.count_nonzero(r) for r in orders.values()))
        result = {}
        for key, ranks in orders.items():
            rows = np.flatnonzero(ranks)
            files = owners[rows]
            depth = ranks[rows] / counts[files]
            order = np.lexsort((names[files], -base[files], depth))
            result[key] = rows[order[:budget]]
        return result

    def predict(self, inputs, *, gate="initial"):
        """Rank selected files using the initial or refined screening decision."""
        if gate not in ("initial", "refined"):
            raise ValueError("gate must be 'initial' or 'refined'")
        expected = {"file_x","file_base","file_names","line_x","fuzzy_scores","line_file_indices","line_numbers"}
        if set(inputs) != expected:
            raise ValueError(f"Prediction schema mismatch; missing={expected-set(inputs)}, unexpected={set(inputs)-expected}")
        fx = _matrix(inputs["file_x"], len(FEATURE_FIELDS))
        lx = _matrix(inputs["line_x"], len(STRUCTURAL_MODEL_FIELDS))
        base = np.asarray(inputs["file_base"],dtype=float)
        names = np.asarray(inputs["file_names"]).astype(str)
        q = np.asarray(inputs["fuzzy_scores"],dtype=float)
        owners = np.asarray(inputs["line_file_indices"])
        nums = np.asarray(inputs["line_numbers"])
        if base.shape!=(len(fx),) or names.shape!=(len(fx),) or len(set(names))!=len(names):
            raise ValueError("File arrays must align and filenames must be unique")
        if any(a.shape!=(len(lx),) for a in (q,owners,nums)):
            raise ValueError("Line arrays must align")
        if not np.issubdtype(owners.dtype,np.integer) or np.any((owners<0)|(owners>=len(fx))):
            raise ValueError("Invalid line-to-file indices")
        if not np.issubdtype(nums.dtype,np.integer):raise ValueError("Line numbers must be integers")
        if not np.isfinite(base).all() or np.any((base<0)|(base>1)):
            raise ValueError("Invalid file probabilities")
        if not np.isfinite(q).all() or np.any((q<0)|(q>1)):raise ValueError("Invalid fuzzy risks")
        risks = self.risk_anchor.predict(fx,base); probabilities = self.class_anchor.predict(fx,base)
        rank=np.zeros(len(lx),dtype=np.int64);scores=np.full(len(lx),np.nan)
        utility=np.full(len(lx),np.nan);increment=np.full(len(lx),np.nan)
        selected = (base if gate == "initial" else probabilities) >= .5
        for f in np.flatnonzero(selected):
            ix=np.flatnonzero(owners==f)
            if not len(ix):raise ValueError(f"Predicted-positive file has no line inputs: {names[f]}")
            if len(set(nums[ix]))!=len(ix):raise ValueError("Duplicate source lines within file")
            utility[ix]=self.line_anchor.utility(lx[ix])
            r=rank_percentile(q[ix]);u=rank_percentile(utility[ix])
            increment[ix]=.30*np.maximum(u-r,0)
            # Preserve the frozen operation order, including floating-point ties.
            scores[ix]=.70*r+.30*np.maximum(r,u)
            rank[ix]=ordinal_ranks(scores[ix])
        return {"file_names":names,"file_risk_scores":risks,"file_class_probabilities":probabilities,
            "file_decisions":probabilities>=.5,"line_gate":selected,"line_numbers":nums,
            "line_file_indices":owners,"line_ranks":rank,"line_scores":scores,
            "structural_utility":utility,"reinforcement":increment}
