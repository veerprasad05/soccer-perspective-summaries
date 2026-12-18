"""Manifest-driven, match-sharded generation and merge."""
from collections import Counter

from .. import prompt_pilot as pilot
from ..data.common import atomic_jsonl, read_jsonl
from ..steering import generate_with_direction, random_direction
from .design import Arm, PROMPTS, archive_rows, design, put, validate_row


def prepare(study, root, split, selection=None, persist=True):
    grid = design(study, split, selection)
    imports = {}
    if split == "dev":
        for row in archive_rows(study):
            put(imports, row)
    folder = root / split
    total = sum(map(len, grid.values()))
    missing = 0
    pending = []
    for i, (mid, arms) in enumerate(grid.items()):
        wanted = {study.identity(split,mid,a) for a in arms}
        saved = {k:imports[k] for k in wanted & imports.keys()}
        path = folder / f"generated-{i}.jsonl"
        if path.exists():
            for row in read_jsonl(path):
                validate_row(study, split, row, wanted)
                put(saved, row)
        missing += len(wanted - saved.keys())
        if wanted != saved.keys():
            pending.append(i)
        if persist:
            atomic_jsonl(folder/f"import-{i}.jsonl", [imports[k] for k in sorted(wanted & imports.keys())])
    sources = Counter(row["source_file"] for row in imports.values())
    return dict(matches=len(grid), rows=total, reusable=total-missing, missing=missing,
                archived_sources=dict(sources), pending=pending)


class Generator:
    def __init__(self, study):
        from safetensors.torch import load_file
        self.study = study
        self.model = study.generator()
        if self.model.torch.cuda.get_device_name() != "NVIDIA RTX A6000":
            raise ValueError("Final runs require the pilot's RTX A6000 GPU")
        self.summary = load_file(pilot.REF.with_suffix(".safetensors"))
        self.prompt = load_file(pilot.ROOT / "vectors.safetensors")

    def __call__(self, mid, arm):
        messages = self.study.messages(mid, *PROMPTS[arm.prompt])
        delta = None
        if arm.layer:
            ref = self.summary[f"layer_{arm.layer}"].float()
            if arm.method == "summary":
                vector = ref
            elif arm.method == "random":
                vector = random_direction(ref, arm.random_seed, self.model.torch)
            else:
                vector = self.prompt[f"{arm.method}_layer_{arm.layer}"]
                norm = self.study.reference["vector_norms"][str(arm.layer)]
                vector = vector * (norm / vector.norm())
            delta = arm.alpha * vector
        return generate_with_direction(self.model, messages, self.study.settings, arm.layer, delta)


def smoke(study):
    generate = Generator(study)
    for mid in study.train[:2]:
        for prompt, sign in (("balanced",2), ("fan_A",-2), ("fan_B",2)):
            baseline = generate(mid, Arm(prompt))
            method = "A_minus_neutral" if prompt == "balanced" else "A_minus_B"
            steered = generate(mid, Arm(prompt, method, 20, sign))
            if not steered.strip() or not baseline.strip() or baseline != generate(mid, Arm(prompt)):
                raise ValueError(f"Hook/greedy reproduction check failed for {mid} {prompt}")
    mid = study.ids[0]
    archived = next(r for r in read_jsonl(pilot.BASE) if r["match_id"] == mid)
    if generate(mid, Arm()) != archived["output_text"]:
        raise ValueError("A6000 no-hook output differs from original pilot")


def match_rows(study, root, split, i, grid, create=None):
    mid = list(grid)[i]
    folder = root / split
    wanted = {study.identity(split,mid,a):a for a in grid[mid]}
    rows = {}
    path = folder/f"generated-{i}.jsonl"
    generated = []
    for source in (folder/f"import-{i}.jsonl", path):
        if source == path and not path.exists():
            continue
        for row in read_jsonl(source):
            validate_row(study, split, row, wanted)
            put(rows, row)
            if source == path:
                generated.append(row)
    if create and rows.keys() != wanted.keys():
        generate = create(study)
        for key, arm in wanted.items():
            if key in rows:
                continue
            text = generate(mid, arm)
            row = study.entry(split, mid, arm, text, key)
            put(rows, row)
            generated.append(row)
            atomic_jsonl(path, generated)
    if rows.keys() != wanted.keys():
        raise ValueError(f"Incomplete generation grid for {mid}")
    return list(rows.values())


def merge(study, root, split, grid):
    rows = [r for i in range(len(grid)) for r in match_rows(study,root,split,i,grid)]
    atomic_jsonl(root/split/"merged.jsonl", rows)
    return rows
