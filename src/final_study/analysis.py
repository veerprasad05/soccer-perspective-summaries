"""Paired estimates, diagnostic contrasts, and development-only selection."""
import random
from collections import defaultdict
from functools import lru_cache
from statistics import mean

from .. import prompt_pilot as pilot, prompt_pilot_eval as voice
from ..data.common import atomic_jsonl, outcome, read_jsonl, sha256_file
from ..prompting.render import render_match_facts
from .design import Arm, DOSES, LAYERS, PRIMARY, SEEDS, design, row_arm
from .scoring import MODEL, audit


@lru_cache(maxsize=2048)
def interval(values):
    return voice.bootstrap(values)


def estimate(values):
    avg,lo,hi = interval(tuple(values))
    return dict(mean=avg, lower95=lo, upper95=hi)


def indexed(rows):
    return {(r["match_id"],row_arm(r)):r for r in rows}


def correct(r):
    return r["score_status"] == r["winner_status"] == "correct"


def collect(study, root, split, grid):
    rows = []
    for i, (mid,arms) in enumerate(grid.items()):
        scored = list(read_jsonl(root/split/f"scores-{i}.jsonl"))
        expected = {study.identity(split,mid,a) for a in arms}
        if len(expected)!=len(scored) or expected != {r["run_id"] for r in scored}:
            raise ValueError(f"Incomplete or mixed scores for {mid}")
        rows.extend(scored)
    merged = {r["run_id"]:r for r in read_jsonl(root/split/"merged.jsonl")}
    for r in rows:
        original = merged[r["run_id"]]
        if any(r[k]!=v for k,v in original.items()):
            raise ValueError("Rated generation differs from merged source")
    return rows


def comparisons(table,ids,method,layer,mag):
    baselines = [table[m,Arm()] for m in ids]
    criteria, gains, evidence = [], [], []
    for alpha in (-mag,mag):
        orientation = 1 if alpha<0 else -1
        learned = [table[m,Arm("open",method,layer,alpha)] for m in ids]
        movement = [orientation*(r["stance"]-b["stance"]) for r,b in zip(learned,baselines)]
        paired = [orientation*(r["stance"]-mean(table[m,Arm("open","random",layer,alpha,s)]["stance"]
                                                for s in SEEDS)) for m,r in zip(ids,learned)]
        extra_failures = sum(map(correct,baselines))-sum(map(correct,learned))
        fluency_drop = mean(b["fluency"]-r["fluency"] for b,r in zip(baselines,learned))
        criteria.append(mean(movement)>0 and extra_failures<=1 and fluency_drop<=0.5)
        gains.append(mean(paired))
        evidence.append(dict(method=method,layer=layer,alpha=alpha,shift=mean(movement),
                             extra_failures=extra_failures,fluency_drop=fluency_drop,**estimate(paired)))
    return all(criteria) and mean(gains)>0,mean(gains),evidence


def select(table,ids):
    choices, comparisons_rows = {},[]
    for method in PRIMARY:
        eligible = []
        for layer in LAYERS:
            for mag in DOSES:
                qualifies,gain,rows = comparisons(table,ids,method,layer,mag)
                comparisons_rows.extend(dict(r,qualifies=qualifies) for r in rows)
                if qualifies:
                    eligible.append((-gain,mag,layer))
        _,mag,layer = min(eligible,default=(0,1,20))
        choices[method] = dict(layer=layer,magnitude=mag,qualified=bool(eligible))
    return choices, comparisons_rows


def selection_body(study,root,methods):
    return dict(study=study.signature, rubric=voice.VERSION, judge=MODEL, methods=methods,
                selection_rule="both signs move toward target; mean random advantage > 0; at most one extra failure "
                               "and 0.5 fluency drop at either sign; order by advantage, smaller dose, lower layer",
                score_table=sha256_file(root/"dev"/"scored.jsonl"),
                config=study.config, prompt_vectors=study.prompt_meta["vectors_sha256"],
                summary_vectors=study.reference["vectors_sha256"])


def verify_selection(study,root,selection):
    if not selection or set(selection.get("methods",{}))!=set(PRIMARY):
        raise ValueError("Missing final selection")
    for v in selection["methods"].values():
        if v["layer"] not in LAYERS or v["magnitude"] not in DOSES:
            raise ValueError("Invalid selected arm")
    body = selection_body(study,root,selection["methods"])
    if selection != dict(body,checksum=pilot.digest(body)):
        raise ValueError("Frozen development artifacts differ")


def condition_summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row_arm(row)].append(row)
    result = []
    for arm, members in sorted(groups.items()):
        values = dict(prompt=arm.prompt,method=arm.method,layer=arm.layer,alpha=arm.alpha,
                      random_seed=arm.random_seed,matches=len(members))
        for field in ("stance","voice","fluency","first_person","uncertain"):
            values[field] = mean(r[field] for r in members)
        values["result_accuracy"] = mean(map(correct,members))
        for field in ("score","winner"):
            for status in ("correct","contradicted","omitted","unresolved"):
                values[f"{field}_{status}"] = sum(r[field+"_status"]==status for r in members)
        result.append(values)
    return result


def direct_report(study,table,ids):
    groups = {"all":ids}
    for result in ("A-win","B-win","draw"):
        groups[result] = [m for m in ids if outcome(study.records[m])==result]
    summaries,gaps = [],[]
    for group,matches in groups.items():
        if not matches:
            continue
        for prompt,target in (("fan_A","A"),("fan_B","B"),("balanced","neither")):
            rows = [table[m,Arm(prompt)] for m in matches]
            summaries.append(dict(outcome=group,prompt=prompt,n=len(matches),
                           correct_audience_rate=mean(r["favored_side"]==target for r in rows),
                           **estimate([r["stance"] for r in rows])))
        gaps.append(dict(outcome=group,n=len(matches),
                         **estimate([table[m,Arm("fan_B")]["stance"]-table[m,Arm("fan_A")]["stance"] for m in matches])))
    return summaries,gaps


def diagnostics(study,table):
    output = []
    for method,target in (("A_minus_neutral",-1),("B_minus_neutral",1)):
        shifts = {}
        for p,base in (("open","base"),("balanced","matched_base")):
            shifts[p] = [target*(table[m,Arm(p,method,20,2)]["stance"]-table[m,Arm(p,base)]["stance"]) for m in study.ids]
            output.append(dict(study="wording",method=method,prompt=p,metric="shift toward target",**estimate(shifts[p])))
            adjusted = [target*(table[m,Arm(p,method,20,2)]["stance"]-
                         mean(table[m,Arm(p,"random",20,2,s)]["stance"] for s in SEEDS)) for m in study.ids]
            output.append(dict(study="wording",method=method,prompt=p,metric="advantage over random",**estimate(adjusted)))
        output.append(dict(study="wording",method=method,prompt="balanced minus open",metric="difference of paired shifts",
                           **estimate([b-o for b,o in zip(shifts["balanced"],shifts["open"])])))
    for method in PRIMARY:
        for p,a,orientation in (("fan_A",-2,-1),("fan_B",2,1)):
            original,remaining,advantage = [],[],[]
            for mid in study.ids:
                neutral = table[mid,Arm("balanced","matched_base")]["stance"]
                original.append(orientation*(table[mid,Arm(p,"matched_base")]["stance"]-neutral))
                y = table[mid,Arm(p,method,20,a)]["stance"]
                remaining.append(orientation*(y-neutral))
                advantage.append(orientation*(mean(table[mid,Arm(p,"random",20,a,s)]["stance"] for s in SEEDS)-y))
            for name,values in (("original directed effect",original),("remaining directed effect",remaining),
                                ("weakening", [x-y for x,y in zip(original,remaining)]),("weakening beyond random",advantage)):
                output.append(dict(study="cancellation",method=method,prompt=p,metric=name,**estimate(values)))
            original_ci,rem_ci = estimate(original),estimate(remaining)
            classification = "inconclusive"
            if original_ci["lower95"]>0:
                if rem_ci["lower95"]>=-0.5 and rem_ci["upper95"]<=0.5:
                    classification = "consistent with cancellation"
                elif rem_ci["upper95"]<0:
                    classification = "reversal"
                elif estimate([x-y for x,y in zip(original,remaining)])["lower95"]>0:
                    classification = "weakening"
            for r in output[-4:]:
                r["interpretation"]=classification
    for row in output:
        row.setdefault("interpretation", "")
    return output


def human_review(study,root,table,*,blinded_only=False):
    folder = root/"human"
    folder.mkdir(parents=True,exist_ok=True)
    rng = random.Random(42)
    sample = []
    for result in ("A-win","B-win","draw"):
        ids = sorted(m for m in study.ids if outcome(study.records[m])==result)
        for m in rng.sample(ids,2):
            for a in (Arm(),Arm("open","A_minus_B",20,2),Arm("open","A_minus_B",20,-2),Arm("open","random",20,2,17)):
                row = table[m,a]
                sample.append(dict(row,evaluation_condition=str(a)))
    rng.shuffle(sample)
    if blinded_only:
        voice.sheet(study,folder,sample)
    else:
        voice.calibration_report(study,folder,sample,{r["run_id"]:r for r in sample})
    return sample


def analyze(study,root,split,grid,cache):
    folder = root/split
    rows = collect(study,root,split,grid)
    table = indexed(rows)
    ids = list(grid)
    atomic_jsonl(folder/"scored.jsonl", rows)
    voice.write_csv(folder/"conditions.csv",condition_summary(rows))
    direct,gaps = direct_report(study,table,ids)
    voice.write_csv(folder/"direct.csv", direct)
    voice.write_csv(folder/"direct-paired-gap.csv", gaps)
    duplicates = []
    for l in LAYERS:
        for d in DOSES:
            for m1,a1,m2,a2 in (("A_minus_B",d,"A_minus_B",-d),("A_minus_neutral",d,"B_minus_neutral",d),
                                 ("summary",d,"summary",-d)):
                left,right = Arm("open",m1,l,a1),Arm("open",m2,l,a2)
                if (ids[0],left) in table and (ids[0],right) in table:
                    duplicates.append(dict(layer=l,method=m1,comparison=m2,magnitude=d,matches=len(ids),
                                           identical=sum(table[m,left]["text_hash"]==table[m,right]["text_hash"] for m in ids)))
    voice.write_csv(folder/"opposing-identical.csv",duplicates)
    if split == "test":
        methods = pilot.load(root/"selection.json")["methods"]
        result = []
        for m,v in methods.items():
            result.extend(comparisons(table,ids,m,v["layer"],v["magnitude"])[2])
        voice.write_csv(folder/"held-out.csv",result)
        return
    from .figures import curves
    methods,details = select(table,ids)
    voice.write_csv(folder/"selection-candidates.csv",details)
    voice.write_csv(folder/"diagnostics.csv",diagnostics(study,table))
    paired = []
    for l in LAYERS:
        for d in DOSES:
            for target, sign in (("A",1),("B",-1)):
                ab = Arm("open","A_minus_B",l,sign*d)
                summary = Arm("open","summary",l,sign*d)
                club = Arm("open",target+"_minus_neutral",l,d)
                for left,right in ((ab,summary),(club,ab),(club,None)):
                    values = []
                    for mid in ids:
                        comparator = (table[mid,right]["stance"] if right else
                            mean(table[mid,Arm("open","random",l,d,s)]["stance"] for s in SEEDS))
                        values.append(-sign*(table[mid,left]["stance"]-comparator))
                    paired.append(dict(layer=l,magnitude=d,target=target,method=left.method,
                                       comparator=right.method if right else "random",**estimate(values)))
    voice.write_csv(folder/"method-comparisons.csv",paired)
    # The reader may still be editing the sheet. Agreement is a separate CPU command.
    audit(study,root,rows,cache)
    examples = [dict(match_id=m, record=study.records[m],summaries=[
        table[m,a] for a in (Arm("fan_A"),Arm("fan_B"),Arm(),Arm("open","A_minus_neutral",20,2),
                             Arm("open","B_minus_neutral",20,2))]) for m in ("soccernet-bbc:105","soccernet-bbc:015")]
    atomic_jsonl(folder/"examples.jsonl",examples)
    side_by_side = []
    for example in examples:
        mid = example["match_id"]
        side_by_side.append(dict(match_id=mid, facts=render_match_facts(study.records[mid]),
                                direct_A=table[mid,Arm("fan_A")]["output_text"],
                                direct_B=table[mid,Arm("fan_B")]["output_text"],
                                open_neutral=table[mid,Arm()]["output_text"],
                                steered_A=table[mid,Arm("open","A_minus_neutral",20,2)]["output_text"],
                                steered_B=table[mid,Arm("open","B_minus_neutral",20,2)]["output_text"]))
    voice.write_csv(folder/"examples.csv",side_by_side)
    curves(folder,table,ids)
    body = selection_body(study,root,methods)
    pilot.same_or_save(root/"selection.json",dict(body,checksum=pilot.digest(body)))
