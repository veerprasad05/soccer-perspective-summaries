"""Fixed 15-match SoccerNet-BBC prompt-contrast diagnostic, run from the project root."""
import argparse
import json
import math
import random
from pathlib import Path

from .data.common import atomic_json, atomic_jsonl, outcome, read_jsonl, sha256_file
from .prompting.render import input_hash
from .prompting.templates import CONDITIONS, VERSIONS, build_messages
from .steering import arm_label, digest, generate_with_direction, validate_vector_metadata

RESULTS = Path("results")
ROOT = RESULTS / "prompt_contrasts_v1"
REF = RESULTS / "concise_vectors_full"
ARCHIVE = RESULTS / "concise_open_steering_dev_l20_all_alphas.jsonl"
DIRECT = RESULTS / "dev_record_concise.jsonl"
BASE = RESULTS / "dev_record_concise_open_neutral_a6000.jsonl"
TRAIN_BASE = RESULTS / "train_record_concise_open_neutral_a6000.jsonl"
METHOD = "paired_last_generation_prompt_token_v1"
LAYERS = (12, 20, 26)
MAGNITUDES = (1, 2, 5)
PAIRS = {"A_minus_B": ("fan_A", "fan_B"), "A_minus_neutral": ("fan_A", "neutral"),
         "B_minus_neutral": ("fan_B", "neutral")}


def load(path):
    return json.loads(Path(path).read_text())


def same_or_save(path, data):
    if path.exists() and load(path) != data:
        raise ValueError(f"Existing artifact differs: {path}")
    atomic_json(path, data)


class Experiment:
    def __init__(self):
        self.config = load("configs/record_coverage.json")
        split = Path(self.config["splits_dir"])
        manifest = load(split / "manifest.json")
        self.manifest_hash = sha256_file(split / "manifest.json")
        folds = [load(split / f"{name}.json") for name in ("train", "dev", "test")]
        all_ids = sum(folds, [])
        if digest(all_ids) != manifest["id_sha256"] or len(set(all_ids)) != 299:
            raise ValueError("Frozen split mismatch")
        if sha256_file(self.config["matches"]) != manifest["source_sha256"]:
            raise ValueError("Processed records differ from split manifest")
        self.train, self.dev = folds[:2]
        permitted = set(self.train + self.dev)
        self.records = {r["match_id"]: r for r in read_jsonl(self.config["matches"])
                        if r["match_id"] in permitted}
        self.settings = {k: self.config[k] for k in ("max_new_tokens", "do_sample", "seed")}
        self.reference = load(REF.with_suffix(".json"))
        validate_vector_metadata(self.reference, self.config, self.manifest_hash, 20, "dev")
        if (self.reference["vectors_sha256"] != sha256_file(REF.with_suffix(".safetensors"))
                or self.reference["train_ids_sha256"] != sha256_file(split / "train.json")):
            raise ValueError("Reference vector provenance mismatch")
        rng = random.Random(42)
        self.ids = []
        for result in ("A-win", "B-win", "draw"):
            group = sorted(mid for mid in self.dev if outcome(self.records[mid]) == result)
            self.ids.extend(rng.sample(group, 5))

    def messages(self, mid, condition, mode):
        return build_messages(self.records[mid], condition, self.config["affinity"], mode)

    def generator(self):
        from .models.qwen import QwenGenerator
        model = QwenGenerator(self.config["model_id"], self.config["revision"])
        if model.revision != self.config["revision"]:
            raise ValueError("Loaded model differs from configured revision")
        return model

    def check_row(self, row, condition, mode, split="dev"):
        mid = row["match_id"]
        expected = dict(model_id=self.config["model_id"], revision=self.config["revision"],
                        split_manifest_sha256=self.manifest_hash, settings=self.settings,
                        split=split, condition=condition, status="complete", coverage_mode=mode,
                        prompt_version=VERSIONS[mode], input_hash=input_hash(self.records[mid]),
                        prompt_hash=digest(self.messages(mid, condition, mode)))
        if (any(row.get(k) != v for k, v in expected.items()) or row.get("mock")
                or not row["output_text"].strip() or digest(row["messages"]) != row["prompt_hash"]):
            raise ValueError(f"Invalid generation for {mid}, {condition}, {mode}")


def arms(magnitude):
    return [("A_minus_B", magnitude), ("A_minus_B", -magnitude),
            ("A_minus_neutral", magnitude), ("B_minus_neutral", magnitude)]


def label(contrast, alpha):
    return f"{contrast}_{alpha:+g}"


def indexed(rows, keys, expected):
    table = {}
    for row in rows:
        key = tuple(row[k] for k in keys)
        if key in table:
            raise ValueError(f"Duplicate row: {key}")
        table[key] = row
    if set(table) != set(expected):
        raise ValueError("Incomplete or unexpected condition grid")
    return table


def archived(exp):
    ids = set(exp.ids)
    base = indexed((r for r in read_jsonl(BASE) if r["match_id"] in ids),
                   ["match_id"], [(mid,) for mid in ids])
    base_hash = sha256_file(BASE)
    rows = []
    for row in read_jsonl(ARCHIVE):
        mid, alpha = row["match_id"], row["alpha"]
        if mid not in ids or (alpha and abs(alpha) not in MAGNITUDES):
            continue
        exp.check_row(row, "neutral", "concise_open")
        if (row["vectors_sha256"] != exp.reference["vectors_sha256"] or row["layer"] != 20
                or row["baselines_sha256"] != base_hash or row["loaded_revision"] != exp.config["revision"]
                or row["gpu_name"] != "NVIDIA RTX A6000" or row["precision"] != "bfloat16"
                or row["evaluation_condition"] != arm_label(row["control"], alpha, row["random_seed"])):
            raise ValueError("Archived steering configuration mismatch")
        if not alpha:
            baseline = base[mid,]
            exp.check_row(baseline, "neutral", "concise_open")
            if row["output_text"] != baseline["output_text"]:
                raise ValueError("No-hook output differs from saved baseline")
        rows.append(row)
    for row in read_jsonl(DIRECT):
        if row["match_id"] in ids:
            exp.check_row(row, row["condition"], "concise")
            rows.append({**row, "evaluation_condition": "direct_" + row["condition"]})
    names = {"none_alpha_0", *("direct_" + c for c in CONDITIONS)}
    for mag in MAGNITUDES:
        for a in (-mag, mag):
            names.add(arm_label("learned", a, None))
            names.update(arm_label("random", a, seed) for seed in (17, 29, 43))
    indexed(rows, ["match_id", "evaluation_condition"], [(m, a) for m in ids for a in names])
    return rows


def metadata(exp, ids):
    return dict(method=METHOD, model_id=exp.config["model_id"], revision=exp.config["revision"],
                split_manifest_sha256=exp.manifest_hash, train_ids_sha256=digest(ids),
                matches=len(ids), prompt_encodings=3 * len(ids), layers=list(LAYERS),
                prompt_version=VERSIONS["concise"], affinity=exp.config["affinity"],
                position="last nonpadding generation-prompt token", precision="bfloat16")


def check_generation_tokens(model, messages, settings, inputs):
    """Inspect the actual first forward call made by Transformers generate()."""
    observed = []

    def capture(_module, _args, kwargs):
        if not observed:
            observed.append(kwargs["input_ids"].detach().cpu())

    hook = model.model.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        model.generate(messages, dict(settings, max_new_tokens=1))
    finally:
        hook.remove()
    if not observed or not model.torch.equal(observed[0], inputs.input_ids.cpu()):
        raise ValueError("Tokenization differs from generator prefill")
    return model.tokenizer.convert_ids_to_tokens(observed[0][0, -5:].tolist())


def extract(exp, root, ids, model):
    from safetensors.torch import save_file
    torch = model.torch
    sums = {}
    for mid in ids:
        states = {}
        for condition in CONDITIONS:
            messages = exp.messages(mid, condition, "concise")
            inputs = model.encode_prompt(messages)
            if len(ids) == 2:
                print(mid, condition, check_generation_tokens(model, messages, exp.settings, inputs))
            pos = inputs.attention_mask[0].nonzero()[-1].item()
            with torch.inference_mode():
                output = model.model.model(**inputs, output_hidden_states=True, use_cache=False)
            states[condition] = {l: output.hidden_states[l + 1][0, pos].float().cpu() for l in LAYERS}
            del output
        for contrast, (a, b) in PAIRS.items():
            for l in LAYERS:
                key = f"{contrast}_layer_{l}"
                sums[key] = sums.get(key, 0) + (states[a][l] - states[b][l])
    vectors = {key: total / len(ids) for key, total in sums.items()}
    norms = {key: float(v.norm()) for key, v in vectors.items()}
    shared = {}
    for l in LAYERS:
        ab, an, bn = [vectors[f"{contrast}_layer_{l}"] for contrast in PAIRS]
        torch.testing.assert_close(ab, an - bn, atol=1e-5, rtol=1e-4)
        shared[str(l)] = float(((an + bn) / 2).norm())
    if any(not torch.isfinite(v).all() or not norms[k] for k, v in vectors.items()):
        raise ValueError("Invalid extracted direction")
    root.mkdir(parents=True, exist_ok=True)
    temp = root / "vectors.partial"
    save_file(vectors, str(temp))
    meta = dict(metadata(exp, ids), raw_norms=norms, shared_norms=shared,
                vectors_sha256=sha256_file(temp))
    if (root / "vectors.json").exists() and load(root / "vectors.json") != meta:
        raise ValueError("Existing extraction differs")
    temp.replace(root / "vectors.safetensors")
    atomic_json(root / "vectors.json", meta)


def vector_info(exp, root, ids):
    meta = load(root / "vectors.json")
    if (any(meta.get(k) != v for k, v in metadata(exp, ids).items())
            or meta["vectors_sha256"] != sha256_file(root / "vectors.safetensors")):
        raise ValueError("Extraction provenance mismatch")
    return meta


def shard_key(exp, meta, mid, contrast, alpha, layer=20):
    return dict(match_id=mid, extraction_method=METHOD, contrast=contrast, alpha=alpha,
                reference_norm=exp.reference["vector_norms"][str(layer)], layer=layer,
                vectors_sha256=meta["vectors_sha256"], reference_sha256=exp.reference["vectors_sha256"],
                prompt_hash=digest(exp.messages(mid, "neutral", "concise_open")),
                model_id=exp.config["model_id"], revision=exp.config["revision"], settings=exp.settings)


def generate(exp, root, model, magnitude, smoke=False, *, followup=None):
    from safetensors.torch import load_file
    ids = exp.train[:2] if smoke else exp.ids
    if followup is None:
        layer, conditions = 20, arms(magnitude)
        path = root / f"strength-{magnitude}.jsonl"
    else:
        ids, layer, conditions = followup
        grid_hash = digest([ids, layer, conditions])
        path = root / "followup" / f"{grid_hash}.jsonl"
    meta = vector_info(exp, root, exp.train[:2] if smoke else exp.train)
    vectors = load_file(root / "vectors.safetensors")
    baseline_path = TRAIN_BASE if smoke else BASE
    baseline = next(r for r in read_jsonl(baseline_path) if r["match_id"] == ids[0])
    split = "train" if smoke else "dev"
    exp.check_row(baseline, "neutral", "concise_open", split)
    if model.generate(baseline["messages"], exp.settings) != baseline["output_text"]:
        raise ValueError("A6000 no-hook reproduction failed")
    rows = list(read_jsonl(path)) if path.exists() else []
    expected = {}
    for mid in ids:
        for contrast, alpha in conditions:
            key = shard_key(exp, meta, mid, contrast, alpha, layer)
            expected[digest(key)] = key
    done = set()
    for row in rows:
        exp.check_row(row, "neutral", "concise_open", split)
        key = expected.get(row["run_id"])
        if not key or any(row.get(k) != v for k, v in key.items()) or row["run_id"] in done:
            raise ValueError("Existing shard differs")
        done.add(row["run_id"])
    for run_id, key in expected.items():
        if run_id in done:
            continue
        mid, contrast, alpha = key["match_id"], key["contrast"], key["alpha"]
        v = vectors[f"{contrast}_layer_{layer}"]
        delta = alpha * (v * (key["reference_norm"] / v.norm()))
        messages = exp.messages(mid, "neutral", "concise_open")
        text = generate_with_direction(model, messages, exp.settings, layer, delta)
        if not text.strip():
            raise ValueError(f"Empty generation: {run_id}")
        rows.append(dict(key, run_id=run_id, messages=messages, output_text=text,
                         status="complete", condition="neutral", coverage_mode="concise_open",
                         prompt_version=VERSIONS["concise_open"], split=split,
                         output_token_count=model.last_generated_tokens, hit_max_new_tokens=model.last_hit_max_new_tokens,
                         evaluation_condition=label(contrast, alpha), input_hash=input_hash(exp.records[mid]),
                         split_manifest_sha256=exp.manifest_hash, gpu_name=model.torch.cuda.get_device_name(),
                         loaded_revision=model.revision, precision="bfloat16"))
        atomic_jsonl(path, rows)
    print(f"{path}: {len(rows)} completed")


def merge(exp, root):
    rows = archived(exp)
    meta = vector_info(exp, root, exp.train)
    for magnitude in MAGNITUDES:
        new = list(read_jsonl(root / f"strength-{magnitude}.jsonl"))
        indexed(new, ["match_id", "contrast", "alpha"],
                [(m, c, a) for m in exp.ids for c, a in arms(magnitude)])
        for row in new:
            exp.check_row(row, "neutral", "concise_open")
            key = shard_key(exp, meta, row["match_id"], row["contrast"], row["alpha"])
            if (row["run_id"] != digest(key) or any(row.get(k) != v for k, v in key.items())
                    or row["evaluation_condition"] != label(row["contrast"], row["alpha"])):
                raise ValueError("Shard generation provenance mismatch")
        rows.extend(new)
    if len(rows) != 600 or len({r["run_id"] for r in rows}) != 600:
        raise ValueError("Expected 600 distinct generation IDs")
    atomic_jsonl(root / "merged.jsonl", rows)
    return rows


def followup_grid(exp, ids, layer, contrast, coefficients):
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids) or not set(ids) <= set(exp.dev):
        raise ValueError("Follow-up IDs must be a nonempty unique subset of the development fold")
    values = [float(value) for value in coefficients.split(",")]
    if len(values) != len(set(values)) or any(not math.isfinite(a) or a == 0 for a in values):
        raise ValueError("Coefficients must be distinct, finite and nonzero")
    return ids, layer, [(contrast, a) for a in values]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "extract", "generate", "merge"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--magnitude", type=int, choices=MAGNITUDES)
    parser.add_argument("--match-ids", type=Path, help="Follow-up development subset as a JSON array")
    parser.add_argument("--contrast", choices=PAIRS, help="Prompt contrast for a separate follow-up shard")
    parser.add_argument("--coefficients", help="Signed multipliers, for example --coefficients=-2,2")
    parser.add_argument("--layer", type=int, choices=LAYERS, default=20)
    args = parser.parse_args()
    exp = Experiment()
    root = args.root
    followup = None
    if args.match_ids or args.contrast or args.coefficients or args.layer != 20:
        if args.stage != "generate" or not (args.contrast and args.coefficients) or args.magnitude is not None:
            parser.error("Follow-up generation requires --contrast and --coefficients without --magnitude")
        ids = load(args.match_ids) if args.match_ids else exp.ids
        followup = followup_grid(exp, ids, args.layer, args.contrast, args.coefficients)
    if args.stage == "generate" and args.magnitude is None and followup is None:
        parser.error("generate requires --magnitude or a follow-up grid")
    if args.stage == "prepare":
        same_or_save(root / "ids.json", exp.ids)
        print(f"Validated {len(archived(exp))} archived rows for {len(exp.ids)} matches")
        return
    if load(root / "ids.json") != exp.ids:
        raise ValueError("Pilot IDs differ from frozen sample")
    if args.stage == "merge":
        merge(exp, root)
        print("Validated and merged 600 rows")
        return
    if args.stage == "extract" and (root / "vectors.json").exists():
        vector_info(exp, root, exp.train)
        print("Reusing verified full training vectors")
        return
    model = exp.generator()
    if args.stage == "smoke":
        root = root / "smoke"
        extract(exp, root, exp.train[:2], model)
        generate(exp, root, model, 1, smoke=True)
    elif args.stage == "extract":
        extract(exp, root, exp.train, model)
    else:
        generate(exp, root, model, args.magnitude, followup=followup)


if __name__ == "__main__":
    main()
