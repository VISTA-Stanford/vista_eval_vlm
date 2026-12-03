
## This run: readers can ask a CT model (ask_ct arm "viewer")

Each patient's session has, besides the CT volume and the slice viewer, one more tool: `ask_ct`, which asks the
MerlinOnc+Qwen CT question-answering model about that patient's CT. Spec: planning/vista_eval_vlm/2026-12-03-ask-ct-died-2yr-ct.md.

- It reads the image only: no history, no other scans. It ranks CTs well on 47 scored findings (VAL AUROC 0.56 to
  0.90, listed in the tool's description) and answers free yes/no, multiple-choice and open questions less well.
- A finding asked by name returns the model's raw P(Yes) and its VAL band: the share of other patients' CTs with a
  similar score whose report had the finding. `ask_ct_bands.md` in the program holds every band. Raw scores are not
  probabilities and differ in scale between findings.
- At most 40 calls a session. You cannot call it yourself; each session's calls and the model's answers are in its
  transcript (tool name `mcp__askct__ask_ct`), so you can see what was asked and what came back.
- The tool, its description and `ask_ct_bands.md` are fixed. You change only the instructions (and the tools/
  folder): which questions to ask, and what the answers mean for death within 1 and 2 years. Interpretation notes
  built from TRAIN outcomes (which findings went with death, at what scores) are what has worked before.
