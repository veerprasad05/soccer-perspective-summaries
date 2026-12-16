import csv
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src import prompt_pilot as pilot
from src import prompt_pilot_eval as scoring
from src import stance_judge
from src.data.common import atomic_jsonl


class PilotTests(unittest.TestCase):
    def test_grid_is_signed_and_balanced(self):
        grid = [pilot.label(c, a) for mag in pilot.MAGNITUDES for c, a in pilot.arms(mag)]
        self.assertEqual(len(set(grid)), 12)
        self.assertIn("B_minus_neutral_+2", grid)
        self.assertNotIn("B_minus_neutral_-2", grid)
        for rows in ([{"m": 1}, {"m": 1}], [], [{"m": 2}]):
            with self.assertRaises(ValueError):
                pilot.indexed(rows, ["m"], [(1,)])

    def test_calibration_is_balanced_and_preserves_human_input(self):
        ids = list(range(15))
        scores = [(1, 0), (0, 1), (1, 1)]
        records = {mid: {"team_a": "City", "team_b": "United",
                         "score": dict(zip(("A", "B"), scores[mid % 3]))} for mid in ids}
        rows = [dict(match_id=mid, evaluation_condition=arm, run_id=f"{mid}-{arm}", output_text="Text")
                for mid in ids for arm in ("direct_fan_A", "direct_fan_B", "direct_neutral", "none_alpha_0")]
        exp = SimpleNamespace(ids=ids, records=records)
        sample = scoring.calibration(exp, rows)
        self.assertEqual(sample, scoring.calibration(exp, reversed(rows)))
        self.assertEqual(len({r["match_id"] for r in sample}), 6)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            entries = scoring.sheet(exp, root, sample)
            entries[0]["favored_team"] = "City"
            scoring.write_csv(root / "human.csv", entries)
            self.assertEqual(scoring.sheet(exp, root, sample)[0]["favored_team"], "City")

    def test_voice_and_stance_separate_and_cached(self):
        record = {"team_a": "City", "team_b": "United", "score": {"A": 1, "B": 1}}
        rows = [dict(run_id=str(i), match_id="m", evaluation_condition=c, output_text="One text")
                for i, c in enumerate(("direct_fan_B", "B_minus_neutral_+2"))]
        body = scoring.request(record, rows[1], "model", "low", 800)
        self.assertNotIn("B_minus_neutral", json.dumps(body))
        self.assertNotIn("voice", stance_judge.SCHEMA["required"])
        fields = dict(favored_team="neither", strength=0, voice=2, fluency=4,
                      rationale="Ambiguous 'we'.", uncertain=True, emotion=0)
        self.assertEqual(scoring.normalize(fields, record)["stance"], 0)
        with self.assertRaises(ValueError):
            scoring.normalize(dict(fields, voice=4), record)
        client = unittest.mock.Mock()
        client.create.return_value = dict(model="model", id="id", status="completed",
            output=[{"content": [{"type": "output_text", "text": json.dumps(fields)}]}])
        with tempfile.TemporaryDirectory() as directory:
            args = SimpleNamespace(output=Path(directory)/"ratings.jsonl", dry_run=False,
                                   model="model", effort="low", max_output_tokens=800)
            for subset in (rows[:1], rows, rows):
                stance_judge.judge_rows(args, {"m": record}, subset, client=client, make_request=scoring.request,
                                        normalize=scoring.normalize, fields=scoring.FIELDS, version=scoring.VERSION)
            self.assertEqual(client.create.call_count, 1)
            self.assertEqual(len(list(pilot.read_jsonl(args.output))), 2)

    def test_followup_rejects_leakage_and_ambiguous_doses(self):
        exp = SimpleNamespace(dev=["m", "n"])
        self.assertEqual(pilot.followup_grid(exp, ["n"], 12, "A_minus_B", "-1,1"),
                         (["n"], 12, [("A_minus_B", -1), ("A_minus_B", 1)]))
        for ids, values in ((["test"], "1"), (["m", "m"], "1"), (["m"], "nan"),
                            (["m"], "0"), (["m"], "2,2")):
            with self.assertRaises(ValueError):
                pilot.followup_grid(exp, ids, 20, "A_minus_B", values)

    def test_paired_statistics_orient_b_and_match_the_random_sign(self):
        record = {"team_a": "City", "team_b": "United", "score": {"A": 1, "B": 1}}
        exp = SimpleNamespace(records={"m": record}, ids=["m"])
        stances = {"none_alpha_0": 0}
        for mag in pilot.MAGNITUDES:
            for c, a in pilot.arms(mag):
                stances[pilot.label(c, a)] = 2 if c == "B_minus_neutral" else 0
            for a in (-mag, mag):
                stances[pilot.arm_label("learned", a, None)] = 0
                for seed in (17, 29, 43):
                    stances[pilot.arm_label("random", a, seed)] = 1 if a > 0 else -1
        rows = [dict(match_id="m", run_id=k, evaluation_condition=k, output_text="Summary") for k in stances]
        ratings = {k: dict(stance=v, voice=0, fluency=4, uncertain=False) for k,v in stances.items()}
        with tempfile.TemporaryDirectory() as directory, patch.object(scoring, "bootstrap", side_effect=lambda v: (v[0],)*3):
            root = Path(directory)
            scoring.report(exp, root, rows, ratings)
            with (root / "contrasts.csv").open() as f:
                primary = {r["comparator"]: float(r["difference"]) for r in csv.DictReader(f)
                           if r["primary"] == "True" and r["club"] == "B" and r["method"] == "club_minus_neutral"}
            self.assertEqual(primary, {"random": 1, "A_minus_B": 2})

    def test_merge_rejects_duplicate_generation_with_correct_count(self):
        exp = SimpleNamespace(train=["t"], ids=["m"], check_row=lambda *args: None)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            rows = [dict(match_id="m", contrast=c, alpha=a) for c,a in pilot.arms(1)]
            rows[-1] = rows[0]
            atomic_jsonl(root / "strength-1.jsonl", rows)
            with patch.object(pilot, "archived", return_value=[]), patch.object(pilot, "vector_info", return_value={}):
                with self.assertRaisesRegex(ValueError, "Duplicate"):
                    pilot.merge(exp, root)
