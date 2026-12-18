"""Final-study stages. All paths are relative to the experiment checkout."""
import argparse
import json
from pathlib import Path

from .. import prompt_pilot as pilot
from ..data.common import read_jsonl
from .analysis import analyze, collect, human_review, indexed
from .design import ROOT, Study, design
from .generate import Generator, match_rows, merge, prepare, smoke
from .scoring import Cache, import_ratings


def execute(stage,root,index=0):
    study = Study()
    manifest = root / "study.json"
    if manifest.exists() and pilot.load(manifest)["signature"] != study.signature:
        raise ValueError("Existing final study uses a different protocol or input artifacts")
    if stage in ("inventory","prepare-dev"):
        info = prepare(study,root,"dev",persist=stage!="inventory")
        # Stance plus blinded result extraction per distinct match/text; cached requests cost zero.
        if stage=="prepare-dev":
            import_ratings(study,root)
            reused = [r for path in (root/"dev").glob("import-*.jsonl") for r in read_jsonl(path)]
            human_review(study,root,indexed(reused),blinded_only=True)
            pilot.same_or_save(root/"study.json",dict(signature=study.signature,config=study.config,
                summary=study.reference,prompt=study.prompt_meta,split_manifest_sha256=study.manifest_hash,
                protocol=study.protocol,primary_rows=5600,diagnostic_rows=270,dev_ids=study.dev,pilot_ids=study.ids))
        print(json.dumps(info))
        return info
    if pilot.load(root/"study.json")["signature"] != study.signature:
        raise ValueError("Study artifacts changed since preparation")
    if stage=="smoke":
        return smoke(study)
    split = "test" if stage.endswith("-test") else "dev"
    selection = None
    if split=="test":
        selection = pilot.load(root/"selection.json")
        study.enable_test(selection,root)
    grid = design(study,split,selection)
    if stage=="prepare-test":
        return prepare(study,root,split,selection)
    if stage.startswith("gen-"):
        match_rows(study,root,split,index,grid,Generator)
    elif stage.startswith("merge-"):
        merge(study,root,split,grid)
    elif stage.startswith("score-"):
        from .scoring import score_match
        score_match(study,root,split,list(grid)[index],index,Cache(root))
    elif stage=="human":
        human_review(study,root,indexed(collect(study,root,split,grid)))
    elif stage.startswith("report-"):
        analyze(study,root,split,grid,Cache(root))
    else:
        raise ValueError(f"Unknown stage {stage}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage")
    parser.add_argument("--index",type=int,default=0)
    parser.add_argument("--root",type=Path,default=ROOT)
    args = parser.parse_args()
    execute(args.stage,args.root,args.index)


if __name__=="__main__":
    main()
