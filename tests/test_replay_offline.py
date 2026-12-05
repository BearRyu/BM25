"""Protocol regression checks with miniature, explicitly synthetic score fixtures."""
import csv
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT = Path(__file__).resolve().parents[1]/"scripts"/"replay_offline.py"
SPEC = importlib.util.spec_from_file_location("replay_qwen", SCRIPT)
replay = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(replay)


class OfflineReplayTests(unittest.TestCase):
    def test_off_list_positives_affect_ideal_and_recall(self):
        ndcg, recall = replay.graded_metrics(["a","z"], {"a":1,"unretrieved":1,"other":0})
        self.assertAlmostEqual(ndcg, 1/(1+1/math.log2(3)))
        self.assertEqual(recall, 0.5)

    def test_secondary_key_is_lexical_rank_not_document_id(self):
        ordered = replay.rank([["z",1.0],["a",1.0],["b",2.0]],1)
        self.assertEqual(replay.order_ids(ordered), ["b","z","a"])

    def test_archive_and_replay_without_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            results, preds, qrels = base/"scores", base/"emitted", base/"data"/"qrels"
            results.mkdir()
            qrels.mkdir(parents=True)
            cands = base/"candidates.jsonl"
            cands.write_text('{"qid":"1","doc_ids":["z","a"]}\n{"qid":"2","doc_ids":["y","b"]}\n',
                             encoding="utf-8")
            for split, qid, relevant in (("dev","1","a"),("test","2","y")):
                (qrels/f"{split}.tsv").write_text(
                    f"query-id\tcorpus-id\tscore\n{qid}\t{relevant}\t1\n{qid}\tofflist\t1\n",
                    encoding="utf-8")
            # Alpha=.25 is the smallest of four options that puts the sole retrieved
            # dev positive first. Different test judgments must never change selection.
            (results/"dev_scores.csv").write_text(
                "qid,docid,candidate_rank,A,B,C0,C025,C05,C075,C1,U,logit_yes,logit_no,logit_Yes,logit_No\n"
                "1,a,2,1,1,1,2,3,4,5,5,3,2,7,2\n1,z,1,1,1,1,1,1,1,1,1,3,2,3,2\n",encoding="utf-8")
            (results/"test_scores.csv").write_text(
                "qid,docid,candidate_rank,A,B,C,U,logit_yes,logit_no,logit_Yes,logit_No\n"
                "2,b,2,0.1,0.10000001,0.3,0.9,0.1,0,0.9,0\n2,y,1,0.1,0.1,0.1,0.1,0.1,0,0.1,0\n",encoding="utf-8")
            snapshot = base/"offline.json.gz"
            subprocess.run([sys.executable,str(SCRIPT),"pack","--results",str(results),
                            "--candidates",str(cands),"--data",str(qrels.parent),
                            "--output",str(snapshot),"--published-alpha","0.25"],
                           check=True,capture_output=True)
            subprocess.run([sys.executable,str(SCRIPT),"replay","--archive",str(snapshot),
                            "--output",str(preds),"--split","test","--qid","2"],
                           check=True,capture_output=True)
            equivalence = json.loads((preds/"score_comparison.json").read_text(encoding="utf-8"))
            self.assertEqual(equivalence["alpha_selected_on_all_dev_queries"],0.25)
            self.assertEqual(equivalence["splits"]["test"]["AB_inverted_document_pairs"],1)
            with (preds/"summary.csv").open(encoding="utf-8",newline="") as f:
                rows = {r["condition"]:r for r in csv.DictReader(f)}
            self.assertEqual(set(rows),set(replay.CONDITIONS))
            self.assertGreater(float(rows["A"]["ndcg_at_10"]),float(rows["B"]["ndcg_at_10"]))


if __name__ == "__main__":
    unittest.main()
