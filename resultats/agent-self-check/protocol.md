# Public-input agent follow-up

The comparison asks whether a prompt to run a small public example produces actual self-checks. The saved files hold the model trajectories and isolated replay verdicts for two runs finished on 13 December 2026. Each run uses the same 15 task statements and seeds 1001–1005 in task and seed order. The baseline uses the original prompt in `scripts/run_agent.py`. The variant inserts this sentence immediately before the final instruction to keep the solution short.

> Before finalizing, if a tool call remains, call your candidate on one small public input and check the returned value.

Both runs used `qwen3:1.7b` Q4_K_M at digest `8f68893c685c3ddff2aa3fffce2aa60a30bb2da65ca488b61fff134a4d1730e7` on Ollama 0.40.21 with an RTX 4060 Laptop GPU. Generation used temperature zero with thinking disabled, a 2,048-token context and a 256-token output cap. Each trial allowed three turns and up to two tool calls per turn. The two conditions shared the same retrieval index and publicly documented inputs. The official assertion suites stayed outside inference.

To repeat the inference, follow the README setup for Ollama and the cached multilingual E5 checkpoint. In a separate checkout run the recorded baseline first, then insert the sentence into the prompt and run the variant using a fresh output file each time.

```bash
python scripts/run_agent.py data/taches.jsonl "$RUN_DIR/baseline.jsonl" \
  --trials 5 --steps 3 --retrieval-python "$MODEL_PY" --encoder "$E5_DIR"
python scripts/run_agent.py data/taches.jsonl "$RUN_DIR/public-input.jsonl" \
  --trials 5 --steps 3 --retrieval-python "$MODEL_PY" --encoder "$E5_DIR"
```

With a fresh output directory, keep the generated trajectories. The official replayer works on the committed scored copies directly.

```bash
python scripts/replay_course.py --results resultats/agent-self-check/baseline.jsonl
python scripts/replay_course.py --results resultats/agent-self-check/public-input.jsonl
```

In this pair of runs neither condition passed any of its 75 trials. Python tool calls went from zero to five. All five variant calls occurred on T09 and consisted of an import and a function definition. They returned empty output. This comparison covers one checkpoint and one follow-up run per condition. The archived agent baseline in `resultats/taches.jsonl` is separate and also scored 0/75.
