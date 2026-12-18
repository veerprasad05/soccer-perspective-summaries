import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import prompt_pilot as pilot, prompt_pilot_eval as voice
from src.data.common import atomic_json, atomic_jsonl, read_jsonl
from src.final_study import analysis, design, generate, scoring, submit


class DesignTests(unittest.TestCase):
    def test_counts_and_direction(self):
        self.assertEqual(len(design.dev_grid()),112)
        extra = design.diagnostics()
        self.assertEqual(len(extra),18)
        self.assertIn(design.Arm("fan_B","A_minus_B",20,2),extra)
        self.assertIn(design.Arm("fan_A","summary",20,-2),extra)
        self.assertIn(design.Arm("balanced","B_minus_neutral",20,2),extra)
        self.assertNotIn(design.Arm("fan_B","random",20,-2,17),extra)

    def test_factuality_outcomes(self):
        r = dict(score_state="stated",goals_A=1,goals_B=1,winner_state="stated",winner="B")
        rec = {"score":{"A":1,"B":1}}
        self.assertEqual(scoring.normalize_result(r,rec)["score_status"],"correct")
        self.assertEqual(scoring.normalize_result(r,rec)["winner_status"],"contradicted")
        for status,expected in (("omitted","omitted"),("ambiguous","unresolved"),("conflicting","contradicted")):
            self.assertEqual(scoring.normalize_result(dict(r,score_state=status),rec)["score_status"],expected)

    def test_select_requires_both_signs_quality_and_advantage(self):
        neutral = dict(stance=0,fluency=5,score_status="correct",winner_status="correct")
        ids = ["one","two"]
        table = {(mid,a):neutral.copy() for mid in ids for a in design.dev_grid()}
        for mid in ids:
            for layer in (12,26):
                for mag in (1,5):
                    for sign in (-1,1):
                        table[mid,design.Arm("open","summary",layer,sign*mag)]["stance"] = -sign
        # An even stronger candidate loses too much fluency.
        for sign in (-1,1):
            for mid in ids:
                table[mid,design.Arm("open","summary",20,2*sign)].update(stance=-2*sign,fluency=3)
        methods,_ = analysis.select(table,ids)
        self.assertEqual(methods["summary"],dict(layer=12,magnitude=1,qualified=True))
        self.assertEqual(methods["A_minus_B"],dict(layer=20,magnitude=1,qualified=False))
        with self.assertRaises(ValueError):
            design.design(object(),"test")

    def test_queue_dependencies_and_failed_element_retry(self):
        active = set()
        commands = []
        def call(args,text=True):
            if args[0]=="squeue":
                return "\n".join(sorted(active))
            commands.append(args)
            job = str(100+len(commands))
            active.add(job)
            return job
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,OPENAI_API_KEY="unit-test"), \
                patch.object(submit.worker,"execute",return_value={"rows":5870,"pending":list(range(50))}):
            root = Path(d)
            submit.submit(root,call=call)
            self.assertEqual(len(commands),10)
            self.assertIn("--dependency=afterok:101",commands[1])
            self.assertIn("--dependency=afterok:105",commands[5])
            submit.submit(root,call=call)
            self.assertEqual(len(commands),10)
            # Simulate a failed dev generator array, with task 7 unfinished.
            active.clear()
            (root/"done").mkdir()
            submit.marker(root,"smoke",0).touch()
            for i in range(50):
                if i!=7:
                    submit.marker(root,"gen-dev",i).touch()
            submit.submit(root,call=call)
            self.assertIn("--array=7%2",commands[10])
            self.assertIn("--dependency=afterok:111",commands[11])


@unittest.skipUnless(pilot.ARCHIVE.exists() and (pilot.ROOT/"merged.jsonl").exists(),
                     "private synced experiment artifacts required")
class PilotIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.study = design.Study()

    def test_reconstruct_pilot_and_reproduce_all_primary_intervals(self):
        study = self.study
        rows = {}
        for r in design.archive_rows(study):
            design.put(rows,r)
        archived = list(read_jsonl(pilot.ROOT/"merged.jsonl"))
        ratings = voice.read_ratings(pilot.ROOT/"ratings.jsonl",study,archived)
        reconstructed = []
        for r in archived:
            c = r["evaluation_condition"]
            if c.startswith("direct_"):
                p = "balanced" if r["condition"]=="neutral" else r["condition"]
                a = design.Arm(p)
            elif r.get("contrast"):
                a = design.Arm("open",r["contrast"],20,r["alpha"])
            elif r["control"]=="none":
                a = design.Arm()
            else:
                method = "random" if r["control"]=="random" else "summary"
                a = design.Arm("open",method,20,r["alpha"],r.get("random_seed") or 0)
            verified = rows[study.identity("dev",r["match_id"],a)]
            self.assertEqual(verified["output_text"],r["output_text"])
            reconstructed.append(dict(verified,stance=ratings[r["run_id"]]["stance"]))
        self.assertEqual(len(reconstructed),600)
        table = analysis.indexed(reconstructed)
        with (pilot.ROOT/"contrasts.csv").open() as f:
            for r in csv.DictReader(f):
                if r["primary"]!="True":
                    continue
                target = r["club"]
                a = 2 if target=="A" else -2
                method = target+"_minus_neutral" if r["method"]=="club_minus_neutral" else r["method"]
                dose = 2 if r["method"]=="club_minus_neutral" else a
                base = [design.Arm("open",r["comparator"],20,a)]
                if r["comparator"]=="random":
                    base = [design.Arm("open","random",20,dose,s) for s in design.SEEDS]
                values = [(1 if target=="B" else -1)*(table[m,design.Arm("open",method,20,dose)]["stance"]
                          -sum(table[m,b]["stance"] for b in base)/len(base)) for m in study.ids]
                new = analysis.estimate(values)
                for field,old in (("mean","difference"),("lower95","lower95"),("upper95","upper95")):
                    self.assertAlmostEqual(new[field],float(r[old]))

    def test_partial_followup_and_resume(self):
        study = self.study
        original = next(read_jsonl(pilot.ROOT/"strength-1.jsonl"))
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # This historical row has all the metadata expected of a follow-up.
            (root/"followup").mkdir()
            path = root/"followup"/"subset.jsonl"
            # Follow-up CLI records signed multipliers as floats; verify the original
            # run digest before converting the arm to the canonical integer dose.
            key = pilot.shard_key(study, study.prompt_meta, original["match_id"],
                                  original["contrast"], float(original["alpha"]), 12)
            original = dict(original) | key | {"run_id":pilot.digest(key)}
            atomic_jsonl(path,[original])
            with patch.object(pilot,"ROOT",root):
                self.assertTrue(any(r["source_id"]==original["run_id"] for r in design.archive_rows(study)))
                atomic_jsonl(path,[original,original])
                with self.assertRaisesRegex(ValueError,"Duplicate"):
                    list(design.archive_rows(study))
                atomic_jsonl(path,[dict(original,vectors_sha256="stale")])
                with self.assertRaisesRegex(ValueError,"provenance"):
                    list(design.archive_rows(study))

    def test_test_gate_rejects_modified_selection_and_score_table(self):
        methods = {m:dict(layer=20,magnitude=1,qualified=False) for m in design.PRIMARY}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_jsonl(root/"dev/scored.jsonl",[])
            body = analysis.selection_body(self.study,root,methods)
            selection = dict(body,checksum=pilot.digest(body))
            analysis.verify_selection(self.study,root,selection)
            with self.assertRaises(ValueError):
                self.study.enable_test(None,root)
            with self.assertRaises(ValueError):
                self.study.enable_test(dict(selection,checksum="modified"),root)
            atomic_jsonl(root/"dev/scored.jsonl",[{"different":True}])
            with self.assertRaises(ValueError):
                self.study.enable_test(selection,root)

    def test_checkpoint_resume(self):
        study = self.study
        mid = study.ids[0]
        grid = {mid:[design.Arm(),design.Arm("open","summary",20,2)]}
        calls = []
        def generate_one(m,a):
            calls.append(a)
            if len(calls)==2:
                raise RuntimeError("interrupted")
            return "fixture"
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            atomic_jsonl(root/"dev/import-0.jsonl",[])
            with self.assertRaisesRegex(RuntimeError,"interrupted"):
                generate.match_rows(study,root,"dev",0,grid,lambda _:generate_one)
            self.assertEqual(len(generate.match_rows(study,root,"dev",0,grid,lambda _:generate_one)),2)
            self.assertEqual(len(calls),3)
