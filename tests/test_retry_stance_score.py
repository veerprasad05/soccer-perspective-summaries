import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

from src import prompt_pilot_eval as voice
from src.final_study.scoring import Cache, MODEL
from src.retry_stance_score import run_with_retries


class RetryStanceTests(unittest.TestCase):
    def test_validated_cache_reused_and_rejected_response_replaced(self):
        record = {"team_a": "City", "team_b": "United", "score": {"A": 1, "B": 0}}
        first, second = [voice.request(record, {"output_text": text}, MODEL, "low", 800)
                         for text in ("City won.", "United lost.")]
        def response(strength):
            rating = dict(favored_team="neither", strength=strength, emotion=0, voice=0,
                          fluency=5, uncertain=False, rationale="Plain reporting.")
            return dict(id="response", model=MODEL, status="completed", output=[
                {"content": [{"type": "output_text", "text": json.dumps(rating)}]}])
        client = Mock()
        client.create.side_effect = [response(0), response(1), response(0)]
        with tempfile.TemporaryDirectory() as tmp:
            def run():
                cache = Cache(Path(tmp), client)
                cache.rate(first, record, voice.normalize)
                return cache.rate(second, record, voice.normalize)[0]
            self.assertEqual(run_with_retries(run)["stance"], 0)
            self.assertEqual([c.args[0] for c in client.create.call_args_list], [first, second, second])

    def test_bounded_retries_and_unrelated_errors(self):
        for error, count in (("Judge rating violates the stance rubric", 3), ("Mismatched cached judgment", 1)):
            run = Mock(side_effect=ValueError(error))
            with self.assertRaisesRegex(ValueError, error):
                run_with_retries(run)
            self.assertEqual(run.call_count, count)
