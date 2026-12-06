# Tokenizer comparison

The pilot encoded the 86 curated documentation texts, six draft English questions, and one Python example with the tokenizer revisions in [the saved run](tokenisation.json). Each text was encoded separately without special tokens. The ratios divide total tokens by total whitespace-delimited words or total Unicode characters, including whitespace.

| Sample | Qwen3 tokens | Qwen3 tokens per word | Qwen3 tokens per character | SmolLM2 tokens | SmolLM2 tokens per word | SmolLM2 tokens per character |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| API documentation | 10,562 | 1.606 | 0.238 | 11,486 | 1.747 | 0.259 |
| English questions | 107 | 1.466 | 0.200 | 118 | 1.616 | 0.220 |
| Python example | 279 | 2.632 | 0.256 | 331 | 3.123 | 0.304 |

The Python example had the highest tokens per word for both models. Whitespace counts a dotted name or an assignment target as a single word, while the tokenizers can split it into smaller pieces. These are pilot observations for six questions and one code sample.

| Text | Qwen3 pieces | SmolLM2 pieces | Observation |
| --- | --- | --- | --- |
| `uncertainties.ufloat` | `unc` + `ert` + `ainties` + `.uf` + `loat` | `unc` + `ertain` + `ties` + `.` + `u` + `float` | Qwen3 groups the dot with the first two letters of the function name. |
| `correlated_values_norm` | `cor` + `related` + `_values` + `_norm` | `cor` + `related` + `_` + `values` + `_` + `norm` | SmolLM2 uses two extra tokens for the underscores in this name. |
| `0.25 m²` | `0` + `.` + `2` + `5` + `Ġm` + `Â²` | `0` + `.` + `2` + `5` + `Ġm` + `Â²` | Both split the digits and decimal point, and handle the unit in two pieces. `Ġ` represents a space in the displayed byte-level pieces. |

The same five-passage RAG prompt costs **1,131 Qwen3 tokens** and **1,266 SmolLM2 tokens**.

| Model | Context limit in the checkpoint configuration | Share of model context | Share of the 2,048-token project budget | Tokens left in the project budget |
| --- | ---: | ---: | ---: | ---: |
| Qwen3 | 40,960 | 2.76% | 55.2% | 917 |
| SmolLM2 | 8,192 | 15.45% | 61.8% | 782 |

The plain prompt includes the instruction, question, passage identifiers, signatures, and docstrings. Chat-message framing and the generated answer also count toward the inference budget.
