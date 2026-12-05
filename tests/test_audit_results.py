import itertools
import math
import unittest

from scripts import audit_results as audit


class RankingAuditTest(unittest.TestCase):
    def test_global_positive_ideal_keeps_missed_documents_in_denominator(self):
        ndcg, recall = audit.evaluate(["u", "r"], {"r": 1, "r_outside": 1, "unrelated": 0})
        second = 1 / math.log2(3)
        self.assertAlmostEqual(ndcg, second / (1 + second))
        self.assertEqual(recall, .5)

    def test_reranker_ties_follow_frozen_retrieval_order(self):
        docs = [audit.ScoredDoc("a", 2, {"B": .1}), audit.ScoredDoc("z", 1, {"B": .1})]
        self.assertEqual(audit.rankings_for(docs, "B"), ["z", "a"])
        self.assertEqual(audit.rankings_for(docs, "BM25"), ["z", "a"])

    def test_alpha_tie_uses_smallest_value(self):
        scores = {label: 1.0 for label in audit.ALPHAS.values()}
        docs = {"q": [audit.ScoredDoc("match", 1, scores)]}
        alpha, results = audit.calculate_dev(docs, {"q": {"match": 1}})
        self.assertEqual(set(results.values()), {(1.0, 1.0)})
        self.assertEqual(alpha, 0.)

    def test_rank_equivalence_detects_numerically_small_swaps(self):
        docs = {"q": [
            audit.ScoredDoc("a", 1, {"A": .500001, "B": .5, "U": .5, "C": .5}),
            audit.ScoredDoc("b", 2, {"A": .5, "B": .500001, "U": .500001, "C": .500001}),
        ]}
        check = audit.compare_heads(docs, alpha=.5)
        self.assertEqual(check["a_b_rank_inversions"], 1)
        self.assertEqual(check["same_set_top_10"], 1)
        self.assertEqual(check["same_ordered_top_10"], 0)

    def test_raw_logit_check_rejects_wrong_full_head(self):
        logits = {"logit_yes": 4., "logit_no": 2.5, "logit_Yes": 2., "logit_No": 1.25,
                  "A": 1.5, "B": 1.5, "U": .75}
        scored = {"q": [audit.ScoredDoc("d", 1, logits)]}
        self.assertTrue(audit.raw_logit_agreement(scored)["lowercase_full_margin_exact_on_all_documents"])
        logits["A"] = 1.51
        with self.assertRaisesRegex(ValueError, "lowercase logits"):
            audit.raw_logit_agreement(scored)

    def test_pool_coverage_keeps_queries_without_candidate_positive(self):
        qrels = {"1": {"off1": 1, "off2": 1}, "2": {"hit": 1}}
        cov = audit.coverage(qrels, {"1": ["decoy"], "2": ["hit"]})
        self.assertEqual(cov["ids_without_positive_candidate"], ["1"])
        self.assertAlmostEqual(cov["mean_query_recall_at_20"], .5)
        self.assertAlmostEqual(cov["micro_fraction_positives_in_candidates"], 1 / 3)

    def test_example_reports_the_crossing_document_and_its_judgment_status(self):
        docs = [
            audit.ScoredDoc("unjudged", 1, {"B": 2., "U": 1.5, "C": 1.5}),
            audit.ScoredDoc("relevant", 2, {"B": 1., "U": 2., "C": 2.}),
        ]
        judged = {"relevant": 1}
        quality = audit.all_quality({"q": docs}, {"q": judged}, ["B", "C"])
        example = audit.case_details("q", docs, judged, quality, 1.0)
        relevant, rival = example["moving_relevant_document"], example["crossing_document"]
        self.assertEqual((relevant["rank_b"], relevant["rank_c"]), (2, 1))
        self.assertEqual(rival["doc_id"], "unjudged")
        self.assertIsNone(rival["qrel"])


class TimingAuditTest(unittest.TestCase):
    def test_schedule_needs_all_six_orders_not_just_one_of_each_at_each_position(self):
        def schedule(permutations):
            return {("q", rep, arm): (pos, (rep - 1) * 3 + pos, 0.1)
                    for rep, order in enumerate(permutations, 1) for pos, arm in enumerate(order, 1)}

        orders = list(itertools.permutations("ABC"))
        audit.check_balanced_schedule(schedule(orders), 6, ["q"])
        cyclic = [tuple("ABC"), tuple("BCA"), tuple("CAB")] * 2
        with self.assertRaisesRegex(ValueError, "Unbalanced"):
            audit.check_balanced_schedule(schedule(cyclic), 6, ["q"])

    def test_elapsed_time_normalization_uses_block_length(self):
        row = {"elapsed_ns": "8000000", "inner_calls": "8", "per_call_ms": "1.0"}
        self.assertEqual(audit.read_clock(row, 8), 1.)
        row["per_call_ms"] = "8.0"
        with self.assertRaisesRegex(ValueError, "normalization"):
            audit.read_clock(row, 8)

    def test_hashed_timing_selection_ignores_input_order(self):
        ids = [str(i) for i in range(62)]
        pick = audit.select_timed_queries(ids, "qwen-e2e-v1:", 16)
        self.assertEqual(len(set(pick)), 16)
        self.assertEqual(pick, audit.select_timed_queries(reversed(ids), "qwen-e2e-v1:", 16))
        self.assertNotEqual(pick, ids[:16])

    def test_bootstrap_quantiles_use_linear_interpolation(self):
        import numpy as np
        observations = [3, 8, 2, 1]
        draws = np.array([[0, 0, 2, 2], [0, 1, 2, 3]])
        estimates = audit.reduce_draws(observations, draws, .75)
        self.assertEqual(list(estimates), [3, 4.25])


if __name__ == "__main__":
    unittest.main()
