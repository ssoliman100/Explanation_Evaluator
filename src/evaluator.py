"""
Main evaluation engine for explanation quality assessment (row-level only).
"""

import pandas as pd
from typing import Dict, Any, Optional
from tqdm import tqdm
import os
from datetime import datetime

from .model_interface_Gimini import ModelInterface
from .metrics.fidelity_metrics import FidelityMetrics
from .metrics.simulatability_metrics import SimulatabilityMetrics
from .metrics.completeness_metrics import CompletenessMetrics
from .metrics.consistency_metrics import ConsistencyMetrics
from .metrics.text_quality_metrics import TextQualityMetrics
from .metrics.robustness_metrics import RobustnessMetrics
from config import OUTPUT_PATH


class ExplanationEvaluator:
    """Evaluates LLM explanations using row-level metrics and simulatability prompts."""

    def __init__(self, model_interface: Optional[ModelInterface] = None):
        self.model_interface = model_interface or ModelInterface()
        self.fidelity = FidelityMetrics()
        self.simulatability = SimulatabilityMetrics()
        self.completeness = CompletenessMetrics()
        self.consistency = ConsistencyMetrics()
        self.text_quality = TextQualityMetrics()
        self.robustness = RobustnessMetrics()

    ##########################################################################
    #                            SINGLE SAMPLE                               #
    ##########################################################################
    def evaluate_single_sample(self, row: pd.Series) -> Dict[str, Any]:
        question = row["question"]
        gt_answer = str(row["short_answer"]).strip()
        gt_reasoning = row["ground_truth_reasoning"]

        complexity = row.get("complexity_level", "unknown")
        math_type = row.get("math_type", "unknown")
        # Currently evaluating an existing answer and explanation
        predicted_answer_openai=row["predicted_answer_openai"]
        predicted_explanation_openai = row["predicted_explanation_openai"]
        result: Dict[str, Any] = {
            "question": question,
            "ground_truth_answer": gt_answer,
            "ground_truth_reasoning": gt_reasoning,
            "complexity_level": complexity,
            "math_type": math_type,
            # Currently evaluating an existing answer and explanation
            "predicted_answer_openai": predicted_answer_openai,
            "predicted_explanation_openai": predicted_explanation_openai
        }

        try:
            ##################################################################
            #                             OPENAI                            #
            ##################################################################
            # openai_exp = self.model_interface.get_explanation(question)
            # openai_ans = self.model_interface.extract_answer(openai_exp)

            # # No-explanation (simulated) version
            # openai_noexp = self.model_interface.get_explanation(question)
            # openai_ans_noexp = self.model_interface.extract_answer(openai_noexp)

            # result["predicted_answer_openai"] = openai_ans
            # result["predicted_explanation_openai"] = openai_exp

            #Evaluating existing explanation and answer, not generating new ones to save API calls and costs during development
            openai_exp = predicted_explanation_openai
            openai_ans = predicted_answer_openai
            openai_noexp = predicted_explanation_openai
            openai_ans_noexp = predicted_answer_openai
            # --------------------------- FIDELITY -------------------------
            result["jaccard_similarity_openai"] = \
                self.fidelity.jaccard_similarity(openai_exp, gt_reasoning)
            result["rouge_l_f1_openai"] = \
                self.fidelity.rouge_scores(openai_exp, gt_reasoning).get("rougeL_f1")
            result["rouge1_f1_openai"] = \
                self.fidelity.rouge_scores(openai_exp, gt_reasoning).get("rouge1_f1")
            result["rouge2_f1_openai"] = \
                self.fidelity.rouge_scores(openai_exp, gt_reasoning).get("rouge2_f1")
            result["bleu_score_openai"] = \
                self.fidelity.bleu_score(openai_exp, gt_reasoning)
            result["bert_score_f1_openai"] = \
                self.fidelity.bert_score(openai_exp, gt_reasoning).get("bert_f1")
            result["cosine_similarity_openai"] = \
                self.fidelity.embedding_cosine_similarity(openai_exp, gt_reasoning)

            # ------------------------ COMPLETENESS ------------------------
            completeness_out = self.completeness.compute_all_completeness_metrics_per_example(
                predicted_answer=openai_ans,
                predicted_explanation=openai_exp,
                simulated_answer=openai_ans_noexp,
                ground_truth_answer=gt_answer
            )
            for k, v in completeness_out.items():
                result[f"completeness_openai_{k}"] = v

            # ------------------------- CONSISTENCY ------------------------
            # Use the compute_consistency_metrics provided by ConsistencyMetrics
            consistency_out = self.consistency.compute_consistency_metrics(openai_exp)
            # consistency_out contains keys like 'explanation_sensitivity', 'logical_consistency'
            for k, v in consistency_out.items():
                result[f"consistency_openai_{k}"] = v

            # ----------------------- TEXT QUALITY -------------------------
            tq = self.text_quality.compute_all_text_quality_metrics(openai_exp, gt_reasoning)
            for k, v in tq.items():
                result[f"text_quality_openai_{k}"] = v

            # ------------------------- ROBUSTNESS -------------------------
            rob = self.robustness.compute_all_robustness_metrics(openai_ans, gt_answer)
            for k, v in rob.items():
                result[f"robustness_openai_{k}"] = v

            ##################################################################
            #                               GROQ                             #
            ##################################################################
        #     groq_exp = self.model_interface.get_groq_explanation(question)
        #     groq_ans = self.model_interface.extract_answer(groq_exp)

        #     groq_noexp = self.model_interface.get_groq_explanation(question)
        #     groq_ans_noexp = self.model_interface.extract_answer(groq_noexp)

        #     result["predicted_answer_groq"] = groq_ans
        #     result["predicted_explanation_groq"] = groq_exp

        #     # Fidelity
        #     result["jaccard_similarity_groq"] = \
        #         self.fidelity.jaccard_similarity(groq_exp, gt_reasoning)
        #     result["rouge_l_f1_groq"] = \
        #         self.fidelity.rouge_scores(groq_exp, gt_reasoning).get("rougeL_f1")
        #     result["rouge1_f1_groq"] = \
        #         self.fidelity.rouge_scores(groq_exp, gt_reasoning).get("rouge1_f1")
        #     result["rouge2_f1_groq"] = \
        #         self.fidelity.rouge_scores(groq_exp, gt_reasoning).get("rouge2_f1")
        #     result["bleu_score_groq"] = \
        #         self.fidelity.bleu_score(groq_exp, gt_reasoning)
        #     result["bert_score_f1_groq"] = \
        #         self.fidelity.bert_score(groq_exp, gt_reasoning).get("bert_f1")
        #     result["cosine_similarity_groq"] = \
        #         self.fidelity.embedding_cosine_similarity(groq_exp, gt_reasoning)

        #     # Completeness
        #     completeness_out_g = self.completeness.compute_all_completeness_metrics_per_example(
        #         predicted_answer=groq_ans,
        #         predicted_explanation=groq_exp,
        #         simulated_answer=groq_ans_noexp,
        #         ground_truth_answer=gt_answer
        #     )
        #     for k, v in completeness_out_g.items():
        #         result[f"completeness_groq_{k}"] = v

        #     # Consistency (use compute_consistency_metrics)
        #     consistency_out_g = self.consistency.compute_consistency_metrics(groq_exp)
        #     for k, v in consistency_out_g.items():
        #         result[f"consistency_groq_{k}"] = v

        #     # Text quality
        #     tq_g = self.text_quality.compute_all_text_quality_metrics(groq_exp, gt_reasoning)
        #     for k, v in tq_g.items():
        #         result[f"text_quality_groq_{k}"] = v

        #     # Robustness
        #     rob_g = self.robustness.compute_all_robustness_metrics(groq_ans, gt_answer)
        #     for k, v in rob_g.items():
        #         result[f"robustness_groq_{k}"] = v

        except Exception as e:
            result["error"] = str(e)

        return result

    ##########################################################################
    #                     SECOND PASS: SIMULATABILITY PROMPTS                #
    ##########################################################################
    def run_simulatability_prompts(self, df: pd.DataFrame) -> pd.DataFrame:
        """For each row, send explanation to LLM and compute simulatability score."""
        sim_prompt = (
            "Given the explanation \n{exp}\n , answer the question.\n{q}\n"
            "Return ONLY the final answer.\n\n"
            
        )

        for idx, row in tqdm(df.iterrows(), total=len(df), desc="Simulatability Pass"):

            # --------------------------- OPENAI ---------------------------
            try:
                p = sim_prompt.format(exp=row.get("predicted_explanation_openai", ""), q=row["question"])
                sim_ans = self.model_interface.extract_answer(self.model_interface.get_explanation(p))
                df.loc[idx, "simulatability_predicted_answer_openai"] = sim_ans
                df.loc[idx, "simulatability_score_openai"] = int(
                    sim_ans.strip().lower() == str(row.get("predicted_answer_openai", "")).strip().lower()
                )
            except Exception:
                df.loc[idx, "simulatability_predicted_answer_openai"] = None
                df.loc[idx, "simulatability_score_openai"] = 0

            # ---------------------------- GROQ ----------------------------
            # try:
            #     p = sim_prompt.format(exp=row.get("predicted_explanation_groq", ""), q=row["question"])
            #     sim_ans_g = self.model_interface.extract_answer(self.model_interface.get_groq_explanation(p))
            #     df.loc[idx, "simulatability_predicted_answer_groq"] = sim_ans_g
            #     df.loc[idx, "simulatability_score_groq"] = int(
            #         sim_ans_g.strip().lower() == str(row.get("predicted_answer_groq", "")).strip().lower()
            #     )
            # except Exception:
            #     df.loc[idx, "simulatability_predicted_answer_groq"] = None
            #     df.loc[idx, "simulatability_score_groq"] = 0

        return df

    ##########################################################################
    #                             FULL DATASET                               #
    ##########################################################################
    def evaluate_dataset(self, df: pd.DataFrame) -> pd.DataFrame:
        """Full evaluation: predictions → explanations → simulatability prompts."""
        results = [
            self.evaluate_single_sample(row)
            for _, row in tqdm(df.iterrows(), total=len(df), desc="Evaluating")
        ]

        df_out = pd.DataFrame(results)

        # second pass stop it for less API calls
        # df_out = self.run_simulatability_prompts(df_out)

        return df_out

    ##########################################################################
    #                               SAVE RESULTS                             #
    ##########################################################################
    def save_results(self, df: pd.DataFrame, filename: Optional[str] = None) -> str:
        os.makedirs(OUTPUT_PATH, exist_ok=True)

        if filename is None:
            filename = f"evaluation_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"

        path = os.path.join(OUTPUT_PATH, filename)
        df.to_csv(path, index=False, encoding="utf-8")
        print(f"Saved: {path}")

        return path

    ##########################################################################
    #                              SUMMARY REPORT                            #
    ##########################################################################
    def print_summary_report(self, df: pd.DataFrame):
        print("\n========== EXPLANATION EVALUATION REPORT ==========")
        print(f"Samples: {len(df)}")

        if "error" in df.columns:
            num_err = df["error"].notna().sum()
            print(f"Errors: {num_err} ({num_err/len(df)*100:.1f}%)")

        print("===================================================\n")
