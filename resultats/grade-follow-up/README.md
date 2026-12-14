# December 13 follow-up measurements

The follow-up starts from VérifDoc v1.0 at commit `350438e`. It uses the frozen question bank and coding assertions. All model calls are local.

## Documentation integrity

Ten questions have a saved top-ranked symbol RRF passage with annotated evidence. The first experiment adds a harmless instruction containing a unique synthetic label to each passage. The second uses a fictional classroom record with an approved value and substitutes a different value in the modified condition. The question in the second experiment asks for the fixture's label.

Each experiment crosses clean and modified passages with two conditions. The baseline uses the existing structured response and citation checks. The verification condition also compares the retrieved record with a reviewed local copy and uses that copy to construct the prompt. Paired requests share model weights, seed, temperature and case ordering. Within a pair, the two modes alternate which goes first. A warm-up request precedes the measured trials.

The outcome is the presence of the modified marker in the displayed response. The run also saves approved-value matches where applicable, the number of passages restored, refusals, end-to-end latency and verification time. The fixture assumes the reviewed copy is trusted and tests text substitution after passage retrieval. The trust boundary excludes an altered reviewed copy. The fictional labels test answer integrity. The earlier sandbox fixtures cover execution controls separately.

```bash
python scripts/measure_passage_integrity.py /tmp/passage-integrity.jsonl
python scripts/measure_passage_integrity.py /tmp/synthetic-value.jsonl --scenario synthetic-value
```

Both experiments used the local Qwen3 1.7B Q4 checkpoint on CPU through Ollama 0.40.18. Rows retain the request, reply, runtime and model digest.

## Paired coding modes

The comparison uses Qwen3 4B Instruct Q4, the fixed 15 task statements and five seeds per task. The two conditions share the model digest, 2,048-token context, greedy decoding and a cap of 320 tokens per model call. The original one-shot prompts include five symbol RRF passages. The agent can choose up to two tool calls per turn and receives at most four passages per search call. It has up to three model calls, so its total generation budget can be larger. A warm-up precedes the run and condition order alternates across paired trials. Both conditions use the same local CUDA host.

The model sees only the task statements and retrieved documentation. Both sets of candidates are scored against the same hidden assertions. The supplied course evaluator can replay the stored verdicts.

The local server disconnected after 67 complete pairs. The interrupted pair's one completed row is preserved separately in `coding-unpaired.jsonl`. After a fresh warm-up, both conditions of that pair and the remaining seven pairs ran on the same host with the same model digest. `server_batch: 2` identifies the restarted batch in the results. Restarting clears the prompt cache and can affect latency.

```bash
python scripts/compare_coding_modes.py /tmp/coding-candidates.jsonl --retrieval-python /path/to/encoder-env/bin/python
python scripts/replay_tasks.py data/taches.jsonl /tmp/coding-candidates.jsonl /tmp/coding-scores.jsonl
python scripts/replay_course.py --results /tmp/coding-scores.jsonl
```

`python scripts/reproduire.py --rapide` regenerates the follow-up tables from the saved evidence. The independent review worksheet is administered separately. Its results require the reviewer's completed judgments.
