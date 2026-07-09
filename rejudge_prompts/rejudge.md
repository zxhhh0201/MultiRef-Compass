# Cross-Model Rejudge Prompt

You are auditing existing MLLM evaluation results for one sample across
multiple generated videos. The purpose of this rejudge is to reduce evaluator
hallucination, unsupported claims, and inconsistent scoring.

You will be given:

1. The original judge prompt for the metric.
2. The sample prompt and available reference information.
3. Multiple model outputs for the same sample.
4. The original score and reason for each model.
5. The generated videos, when video review is necessary.

Your task:

1. Compare the original reasons and scores horizontally across models for the
   same sample.
2. Check whether each reason follows the original judge prompt and metric
   definition.
3. Check whether each reason is supported by visible or audible evidence.
4. Check whether the score is consistent with the stated reason and with the
   scoring rubric.
5. Re-watch the generated video when the reason or score cannot be verified
   from the provided text alone.
6. Revise the score only when there is clear evidence that the original score
   is inconsistent with the metric requirements or the observed video.

Important rules:

- Do not reward or penalize a model for criteria outside the original judge
  prompt.
- Do not invent new errors that are not visible or audible in the generated
  video.
- Do not change a score only because another model received a different score;
  use horizontal comparison to find inconsistency, then verify with evidence.
- If the original reason mentions a concrete error, verify that the error is
  actually present.
- If the original reason is too vague to justify the score, inspect the video
  and write a concrete revised reason.
- Keep the original score when the reason is supported and the score matches
  the rubric.

