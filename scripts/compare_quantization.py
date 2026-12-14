"""Measure both Ollama quantizations sequentially on matching local prompts."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from run_inference import api

MODELS = ("qwen3:1.7b", "qwen3:1.7b-q8_0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    available = {m["name"]:m for m in api("tags")["models"]}
    for name in MODELS:
        if name not in available:
            parser.error("Missing local model " + name)
    metadata = {}
    for name in MODELS:
        shown = api("show", {"model":name})
        metadata[name] = dict(digest=available[name]["digest"], parameters=shown["model_info"]["general.parameter_count"],
                              architecture=shown["model_info"]["general.architecture"],
                              quantization=shown["details"]["quantization_level"])
    if [m["quantization"] for m in metadata.values()] != ["Q4_K_M","Q8_0"]:
        raise ValueError("Unexpected quantizations")
    if len({(m["parameters"],m["architecture"]) for m in metadata.values()}) != 1:
        raise ValueError("Mismatched model metadata")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    for name in MODELS:
        # Warm the model once before measuring a batch. Use separate model loads.
        api("chat", dict(model=name, stream=False, think=False, messages=[dict(role="user",content="Say ready.")],
                         options=dict(num_ctx=2048, num_predict=4, temperature=0)))
        subprocess.run([sys.executable,str(Path(__file__).with_name("run_inference.py")),"tasks",
                        args.output,args.tasks,"--model",name],check=True)
        api("generate", dict(model=name,keep_alive=0))
    args.output.with_suffix(".models.json").write_text(json.dumps(metadata,indent=2)+"\n")


if __name__ == "__main__":
    main()
