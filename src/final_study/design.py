"""Frozen treatment definitions and source-artifact validation."""
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

from .. import prompt_pilot as pilot
from ..data.common import read_jsonl, sha256_file
from ..prompting.render import input_hash
from ..steering import arm_label, digest

ROOT = Path("results/final_study_v1")
LAYERS = pilot.LAYERS
DOSES = pilot.MAGNITUDES
SEEDS = (17, 29, 43)
PRIMARY = ("summary", "A_minus_B")
PROMPTS = {"open": ("neutral", "concise_open"), "balanced": ("neutral", "concise"),
           "fan_A": ("fan_A", "concise"), "fan_B": ("fan_B", "concise")}


@dataclass(frozen=True, order=True)
class Arm:
    prompt: str = "open"
    method: str = "base"
    layer: int = 0
    alpha: int = 0
    random_seed: int = 0

    def __post_init__(self):
        # Legacy files serialize the same dose as either 2 or 2.0.
        if int(self.alpha) != self.alpha:
            raise ValueError("Final study uses integer strengths")
        object.__setattr__(self, "alpha", int(self.alpha))


def primary_grid(settings):
    grid = {Arm(p) for p in PROMPTS}
    for method, layer, magnitude in settings:
        for a in (-magnitude, magnitude):
            grid.add(Arm("open", method, layer, a))
            grid.update(Arm("open", "random", layer, a, s) for s in SEEDS)
    return grid


def dev_grid():
    grid = primary_grid((m, l, d) for m in PRIMARY for l in LAYERS for d in DOSES)
    for l in LAYERS:
        for d in DOSES:
            grid.update(Arm("open", c, l, d) for c in ("A_minus_neutral", "B_minus_neutral"))
    return grid


def diagnostics():
    grid = set()
    for p, a, methods in (("balanced", 2, ("A_minus_neutral", "B_minus_neutral")),
                          ("fan_A", -2, PRIMARY), ("fan_B", 2, PRIMARY)):
        grid.add(Arm(p, "matched_base"))
        grid.update(Arm(p, m, 20, a) for m in methods)
        grid.update(Arm(p, "random", 20, a, s) for s in SEEDS)
    return grid


class Study(pilot.Experiment):
    def __init__(self):
        super().__init__()
        self.prompt_meta = pilot.vector_info(self, pilot.ROOT, self.train)
        if pilot.load(pilot.ROOT / "ids.json") != self.ids:
            raise ValueError("Pilot sample differs")
        # Pin the protocol and its prompt/scoring dependencies across queued jobs.
        src = Path(__file__).resolve().parents[1]
        files = [*Path(__file__).parent.glob("*.py"), src/"prompt_pilot.py", src/"prompt_pilot_eval.py",
                 src/"steering.py", src/"stance_judge.py", src/"models/qwen.py",
                 src/"prompting/templates.py", src/"prompting/render.py"]
        self.protocol = {str(p.resolve().relative_to(src)):sha256_file(p) for p in files}
        self.signature = digest(dict(design="final-v1", protocol=self.protocol, config=self.config, manifest=self.manifest_hash,
                                     summary=self.reference, prompt=self.prompt_meta))
        self.base_hash = sha256_file(pilot.BASE)

    @lru_cache(maxsize=1024)
    def prompt_hash(self, mid, prompt):
        return digest(self.messages(mid, *PROMPTS[prompt]))

    def identity(self, split, mid, arm):
        return digest([self.signature, split, mid, asdict(arm), self.prompt_hash(mid, arm.prompt)])

    def enable_test(self, selection, root):
        from .analysis import verify_selection
        verify_selection(self, root, selection)
        self.test = pilot.load(Path(self.config["splits_dir"]) / "test.json")
        ids = set(self.test)
        self.records.update({r["match_id"]: r for r in read_jsonl(self.config["matches"])
                             if r["match_id"] in ids})

    def entry(self, split, mid, arm, text, source_id):
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Empty generation for {mid}")
        return dict(run_id=self.identity(split, mid, arm), source_id=source_id, split=split,
                    match_id=mid, **asdict(arm), prompt_hash=self.prompt_hash(mid, arm.prompt),
                    output_text=text, text_hash=digest(text))


def archive_rows(study):
    """Use the original arm/run IDs and exact input hashes to identify reusable rows."""
    paths = [pilot.DIRECT, pilot.BASE, pilot.ARCHIVE, *sorted(pilot.ROOT.glob("controls-l*.jsonl")),
             *sorted(pilot.ROOT.glob("strength-*.jsonl")), *sorted((pilot.ROOT/"followup").glob("*.jsonl"))]
    grid = dev_grid()
    for path in paths:
        seen = set()
        for r in read_jsonl(path):
            if r["run_id"] in seen:
                raise ValueError(f"Duplicate archived run ID in {path}")
            seen.add(r["run_id"])
            mid = r["match_id"]
            if mid not in study.dev or r.get("status") != "complete":
                raise ValueError(f"Unexpected archived split/status in {path}")
            if path in (pilot.DIRECT, pilot.BASE):
                p = "open" if path == pilot.BASE else {"neutral": "balanced", "fan_A": "fan_A", "fan_B": "fan_B"}[r["condition"]]
                arm = Arm(p)
                key = {k: r[k] for k in ("match_id","condition","model_id","revision","prompt_hash","settings")}
            elif "contrast" in r:
                if abs(r["alpha"]) not in DOSES:
                    continue
                arm = Arm("open", r["contrast"], r["layer"], r["alpha"])
                if arm not in grid:
                    continue
                key = pilot.shard_key(study, study.prompt_meta, mid, arm.method, r["alpha"], arm.layer)
                if any(r.get(k) != v for k,v in key.items()):
                    raise ValueError(f"Prompt vector provenance mismatch in {path}")
            else:
                method = {"random":"random", "learned":"summary", "none":"base"}[r["control"]]
                if r["alpha"] and abs(r["alpha"]) not in DOSES:
                    continue
                arm = Arm() if method == "base" else Arm("open", method, r["layer"], r["alpha"], r["random_seed"] or 0)
                if arm not in grid:
                    continue
                key = {k:r[k] for k in ("match_id","control","alpha","random_seed","layer","vectors_sha256",
                                          "prompt_hash","settings","baselines_sha256")}
                if (r["vectors_sha256"] != study.reference["vectors_sha256"] or r["baselines_sha256"] != study.base_hash
                        or r["evaluation_condition"] != arm_label(r["control"],r["alpha"],r["random_seed"])):
                    raise ValueError(f"Summary vector provenance mismatch in {path}")
            if path not in (pilot.DIRECT,pilot.BASE) and (r["loaded_revision"] != study.config["revision"]
                    or r["gpu_name"] != "NVIDIA RTX A6000" or r["precision"] != "bfloat16"):
                raise ValueError(f"Archived model/hardware mismatch in {path}")
            study.check_row(r, *PROMPTS[arm.prompt])
            if digest(key) != r["run_id"]:
                raise ValueError(f"Invalid archived run ID in {path}")
            entry = study.entry("dev", mid, arm, r["output_text"], r["run_id"])
            yield dict(entry, source_file=str(path))


def put(rows, row):
    previous = rows.setdefault(row["run_id"], row)
    if previous["text_hash"] != row["text_hash"]:
        raise ValueError(f"Conflicting generations for {row['run_id']}")


def row_arm(row):
    return Arm(**{k:row[k] for k in Arm.__dataclass_fields__})


def validate_row(study, split, row, wanted):
    mid, arm = row["match_id"], row_arm(row)
    if (row["split"] != split or row["run_id"] not in wanted
            or row["run_id"] != study.identity(split, mid, arm)
            or row["prompt_hash"] != study.prompt_hash(mid, arm.prompt)
            or row["text_hash"] != digest(row["output_text"]) or not row["output_text"].strip()):
        raise ValueError("Stale or unexpected final-study generation")


def design(study, split, selection=None):
    if split == "dev":
        main = dev_grid()
        return {m: sorted(main | diagnostics() if m in study.ids else main) for m in study.dev}
    if split != "test" or selection is None:
        raise ValueError("Test generation requires frozen development selection")
    main = primary_grid((m, selection["methods"][m]["layer"], selection["methods"][m]["magnitude"])
                        for m in PRIMARY)
    return {m: sorted(main) for m in study.test}
