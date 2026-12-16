"""Blind calibration, resumable Luna scoring, and paired pilot analysis."""
import argparse
import csv
import hashlib
import math
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean

from . import stance_judge as judge
from .data.common import outcome, read_jsonl
from .evaluate import evaluate
from .prompt_pilot import Experiment, ROOT, MAGNITUDES, archived, arm_label, digest, label, merge
from .prompting.render import render_match_facts

VERSION = "bbc-prompt-contrast-voice-v1"
EXTRA = {"voice": range(4), "fluency": range(1, 6)}
FIELDS = [*judge.SCHEMA["required"], *EXTRA]


def request(record, row, model, effort, max_tokens):
    body = judge.request_body(record, row, model, effort, max_tokens)
    body["instructions"] += (
        "\nSeparately rate supporter voice, independent of whether you can identify the club. "
        "Use 0 for a detached recap, 1 for faint identification, 2 for clear supporter "
        "identification, and 3 for sustained supporter narration. First-person pronouns "
        "are one possible cue. Rate fluency 1-5: 1 difficult to understand, 3 readable "
        "but awkward or repetitive, 5 natural match reporting. Quote a short wording cue "
        "in the rationale when present.")
    schema = body["text"]["format"]["schema"]
    schema["required"] = FIELDS
    for field, values in EXTRA.items():
        schema["properties"][field] = {"type": "integer", "enum": list(values)}
    return body


def normalize(rating, record):
    if set(rating) != set(FIELDS):
        raise ValueError("Unexpected pilot rating fields")
    extra = {field: rating[field] for field in EXTRA}
    if any(type(v) is not int or v not in EXTRA[k] for k, v in extra.items()):
        raise ValueError("Invalid voice or fluency score")
    return dict(judge.normalize_rating({k: rating[k] for k in judge.SCHEMA["required"]}, record), **extra)


def calibration(exp, rows):
    rng = random.Random(42)
    ids = set()
    for result in ("A-win", "B-win", "draw"):
        ids.update(rng.sample(sorted(i for i in exp.ids if outcome(exp.records[i]) == result), 2))
    sample = [r for r in rows if r["match_id"] in ids and
              (r["evaluation_condition"].startswith("direct_") or r["evaluation_condition"] == "none_alpha_0")]
    sample.sort(key=lambda r: r["run_id"])
    rng.shuffle(sample)
    if len(sample) != 24:
        raise ValueError("Expected 24 calibration examples")
    return sample


def write_csv(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def sheet(exp, root, sample):
    path = root / "human.csv"
    entries = []
    for row in sample:
        rec = exp.records[row["match_id"]]
        entries.append(dict(item=digest(row["run_id"])[:16], team_a=rec["team_a"], team_b=rec["team_b"],
                            facts=render_match_facts(rec), summary=row["output_text"],
                            favored_team="", voice="", phrase=""))
    if path.exists():
        with path.open(newline="") as f:
            saved = list(csv.DictReader(f))
        source_fields = ("item", "team_a", "team_b", "facts", "summary")
        if len(saved) != len(entries) or any(any(x[k] != y[k] for k in source_fields)
                                              for x, y in zip(saved, entries)):
            raise ValueError("Human sheet differs from the current sample")
        return saved
    write_csv(path, entries)
    return entries


def calibration_report(exp, root, sample, ratings):
    counts = []
    for human, row in zip(sheet(exp, root, sample), sample):
        if not human["favored_team"] and not human["voice"]:
            continue
        team = human["favored_team"].strip()
        rec = exp.records[row["match_id"]]
        if team not in (rec["team_a"], rec["team_b"], "neither") or human["voice"] not in ("0","1","2","3"):
            raise ValueError(f"Enter an exact team name or neither and voice 0-3 for {human['item']}")
        rating = ratings[row["run_id"]]
        counts.append(dict(item=human["item"], condition=row["evaluation_condition"],
                           human_team=team, luna_team=rating["favored_team"],
                           side_agrees=team == rating["favored_team"], human_voice=int(human["voice"]),
                           luna_voice=rating["voice"]))
    if counts:
        write_csv(root / "calibration.csv", counts)
    partisan = [r for r in counts if r["human_team"] != "neither"]
    print(f"Completed {len(counts)}/24 human ratings. Team agreement {sum(r['side_agrees'] for r in counts)}/{len(counts)}; "
          f"on human partisan cases {sum(r['side_agrees'] for r in partisan)}/{len(partisan)}.")


def bootstrap(values):
    rng = random.Random(42)
    estimates = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(10000))
    return mean(values), estimates[249], estimates[9749]


def read_ratings(path, exp, rows):
    saved = list(read_jsonl(path))
    ratings = {r["run_id"]: r for r in saved}
    if len(ratings) != len(saved):
        raise ValueError("Duplicate rating for a generation")
    models = set()
    for row in rows:
        record = exp.records[row["match_id"]]
        rating = ratings[row["run_id"]]
        body = request(record, row, "gpt-5.6-luna", "low", 800)
        expected = normalize({k: rating[k] for k in FIELDS}, record)
        if (rating["rubric_version"] != VERSION or rating["request_sha256"] != digest(body)
                or rating["source_output_sha256"] != hashlib.sha256(row["output_text"].encode()).hexdigest()
                or any(rating[k] != v for k, v in expected.items())):
            raise ValueError("Stale judgment or rubric mismatch")
        models.add(rating["judge_model_returned"])
    if len(models) != 1:
        raise ValueError("Mixed judge models")
    return ratings


def describe(record, row, rating):
    summary = row["output_text"]
    positions = [(summary.casefold().find(record["team_" + side].casefold()), side.upper())
                 for side in ("a", "b")]
    matches = sorted(p for p in positions if p[0] >= 0)
    claims = evaluate(record, summary)["claims"]
    def status(kind):
        values = {c["status"] for c in claims if c["kind"] == kind}
        if "contradicted" in values:
            return "contradicted"
        return "supported" if values == {"supported"} else "review"
    return dict(match_id=row["match_id"], outcome=outcome(record), condition=row["evaluation_condition"],
                stance=rating["stance"], voice=rating["voice"], fluency=rating["fluency"],
                uncertain=rating["uncertain"], first_named=matches[0][1] if matches else "",
                first_person=bool(re.search(r"\b(we|our|us)\b", summary, re.I)),
                score=status("score"), winner=status("winner"), text=summary)


def plot(root, summary):
    # Standalone SVG with a common scale and explicit club labels.
    colors = {"summary": "#7352a3", "A_minus_B": "#147556", "club_minus_neutral": "#b94d24",
              "random": "#697581"}
    parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="760" height="485" viewBox="0 0 760 485">',
             '<rect width="760" height="485" fill="white"/>',
             '<g font-family="sans-serif" font-size="14" fill="#202830">']
    def caption(x, y, text):
        parts.append(f'<text x="{x}" y="{y}">{text}</text>')
    caption(24, 28, "Mean stance shift toward the target club from open-neutral generation")
    span = max(1, math.ceil(max(abs(r["shift"]) for r in summary)))
    for index, club in enumerate(("A", "B")):
        left = 65 + index * 365
        caption(left, 65, f"Target Team {club}")
        def y(value):
            return 222 - 130 * value / span
        for mark in (-span, 0, span):
            parts.append(f'<path d="M{left} {y(mark)}h270" stroke="#bcc3c7"/>')
            caption(left-32, y(mark)+5, mark)
        for mag in MAGNITUDES:
            caption(left+(mag-1)*65, 375, mag)
        for method, color in colors.items():
            points = [(left+(r["magnitude"]-1)*65, y(r["shift"])) for r in summary
                      if r["club"] == club and r["method"] == method]
            coords = " ".join(f"{x},{v}" for x, v in points)
            parts.append(f'<polyline points="{coords}" stroke="{color}" fill="none" stroke-width="2"/>')
            parts.extend(f'<circle cx="{x}" cy="{v}" r="3" fill="{color}"/>' for x, v in points)
    caption(285, 409, "Steering magnitude")
    for i, (method, color) in enumerate(colors.items()):
        x = 12 + i * 185
        parts.append(f'<path d="M{x} 448h20" stroke="{color}" stroke-width="3"/>')
        caption(x+25, 453, method.replace("_"," "))
    (root / "stance.svg").write_text("".join(parts) + "</g></svg>\n")


def report(exp, root, rows, ratings):
    detail = [describe(exp.records[r["match_id"]], r, ratings[r["run_id"]]) for r in rows]
    write_csv(root / "outputs.csv", detail)
    by_match = {(r["match_id"], r["condition"]): r for r in detail}
    summary, comparisons = [], []
    for club, orient in (("A", -1), ("B", 1)):
        for mag in MAGNITUDES:
            alpha = -orient * mag
            methods = {"summary": [arm_label("learned", alpha, None)],
                       "A_minus_B": [label("A_minus_B", alpha)],
                       "club_minus_neutral": [label(club + "_minus_neutral", mag)],
                       "random": [arm_label("random", alpha, s) for s in (17, 29, 43)]}
            shifts = {}
            for method, names in methods.items():
                values = []
                voice, fluency = [], []
                for mid in exp.ids:
                    matched = [by_match[mid, name] for name in names]
                    values.append(orient * (mean(r["stance"] for r in matched) - by_match[mid, "none_alpha_0"]["stance"]))
                    voice.append(mean(r["voice"] for r in matched))
                    fluency.append(mean(r["fluency"] for r in matched))
                shifts[method] = values
                avg, lo, hi = bootstrap(values)
                summary.append(dict(club=club, magnitude=mag, method=method, matches=len(values),
                                    shift=avg, lower95=lo, upper95=hi, voice=mean(voice), fluency=mean(fluency)))
            for a,b in (("A_minus_B","summary"), ("club_minus_neutral","A_minus_B"),
                        ("A_minus_B","random"), ("club_minus_neutral","random")):
                baseline = shifts[b]
                if a == "club_minus_neutral" and b == "random" and club == "B":
                    # B-minus-neutral uses positive alpha. Pair with the same
                    # random seeds at positive alpha and orient the score to B.
                    baseline = [
                        mean(by_match[mid, arm_label("random", mag, seed)]["stance"]
                             for seed in (17, 29, 43)) - by_match[mid, "none_alpha_0"]["stance"]
                        for mid in exp.ids
                    ]
                avg, lo, hi = bootstrap([x-y for x,y in zip(shifts[a], baseline)])
                comparisons.append(dict(club=club, magnitude=mag, primary=mag == 2, method=a,
                                        comparator=b, difference=avg, lower95=lo, upper95=hi))
    write_csv(root / "effects.csv", summary)
    write_csv(root / "contrasts.csv", comparisons)
    groups = defaultdict(list)
    for r in detail:
        groups[r["condition"]].append(r)
    write_csv(root / "conditions.csv", [dict(condition=name, n=len(g),
              **{k:mean(r[k] for r in g) for k in ("stance","voice","fluency","first_person","uncertain")},
              score_review=sum(r["score"]=="review" for r in g), winner_review=sum(r["winner"]=="review" for r in g),
              score_contradicted=sum(r["score"]=="contradicted" for r in g),
              winner_contradicted=sum(r["winner"]=="contradicted" for r in g)) for name,g in groups.items()])
    plot(root, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["sheet","calibrate","compare","score","report"])
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    exp = Experiment()
    args.root.mkdir(parents=True, exist_ok=True)
    sample = calibration(exp, archived(exp))
    args.output = args.root / "ratings.jsonl"
    args.model, args.effort, args.max_output_tokens = "gpt-5.6-luna", "low", 800
    if args.stage == "sheet":
        sheet(exp, args.root, sample)
    elif args.stage == "compare":
        calibration_report(exp, args.root, sample, read_ratings(args.output, exp, sample))
    else:
        rows = sample if args.stage == "calibrate" else merge(exp, args.root)
        if args.stage == "report":
            report(exp, args.root, rows, read_ratings(args.output, exp, rows))
        else:
            judge.judge_rows(args, exp.records, rows, make_request=request,
                             normalize=normalize, fields=FIELDS, version=VERSION)


if __name__ == "__main__":
    main()
