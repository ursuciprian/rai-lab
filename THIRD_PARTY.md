# Third-Party Artifacts & Runtime Dependencies

This repository (`ursuciprian/rai-lab`, Apache-2.0) contains original code, evaluation harnesses, synthetic test fixtures, and aggregate benchmark metrics/reports. **No third-party model weights, third-party tokenizers, or raw corpora are redistributed in Git.**

The table below credits third-party artifacts fetched at runtime during local experiments and benchmarks:

| Artifact | Upstream Source | License | How Used in `rai-lab` | Redistributed Here? |
|---|---|---|---|---|
| **RO-native BPE tokenizers (`bpe-64k-ro70`, `bpe-96k-ro70`, `bpe-128k-ro70`)** | [`rai-llm/rai-tokenizer-demo`](https://huggingface.co/spaces/rai-llm/rai-tokenizer-demo) (Hugging Face Hub) | `Apache-2.0` | Downloaded at runtime (`tokenizer.json`) for `#g2` fertility/clitic/cedilla bake-offs, `UD_Romanian-RRT` SWA window sizing, Blackwell `lm_head` vocab benchmarks, `125M` proxy shards, WSD annealing dosage, and H-Net byte-vs-BPE ablations. | **No** (downloaded at runtime only) |
| **Romanian Wikipedia CirrusSearch dump (`rowiki-20251229`)** | [Wikimedia Dumps](https://dumps.wikimedia.org/other/cirrussearch/20251229/) | `CC BY-SA 4.0` | Downloaded at runtime to build local pretraining/validation shards (`RAI-42M/100M/300M`, `125M` proxy runs, `H-Net` byte ablation). | **No** (downloaded at runtime only) |
| **Universal Dependencies Romanian RRT (`UD_Romanian-RRT`)** | [UniversalDependencies/UD_Romanian-RRT](https://github.com/UniversalDependencies/UD_Romanian-RRT) | `CC BY-SA 4.0` | Parsed at runtime strictly for structural syntactic dependency-distance statistics (`benchmarks/ro_ud_swa_analysis.py`). | **No** (downloaded at runtime only) |
| **Corpus hygiene audit streams (`FineWeb-2 RO`, `Fulg`)** | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) · [`faur-ai/fulg`](https://huggingface.co/datasets/faur-ai/fulg) | `ODC-BY 1.0` / upstream terms | Streamed in memory (`300` docs/corpus) for aggregate cedilla/hygiene/PII counts (`0` raw text or PII saved). | **No** (streamed in memory only) |
| **Baseline LLMs, tokenizers & embedding models** | Hugging Face Hub (`OpenLLM-Ro/*`, `BSC-LT/salamandra-*`, `Qwen/*`, `faur-ai/LLMic_v2`, `intfloat/multilingual-e5-*`, `sentence-transformers/*`, `neurograf-80k`, `Llama-3.1`, `Gemma-2`, `Mistral`) | Respective upstream licenses (`Apache-2.0`, `MIT`, `CC BY-SA 4.0`, etc.) | Loaded locally with `safetensors`-only (`trust_remote_code=False`) for reproducible evaluation, serving, retrieval, and tokenizer comparisons. | **No** (fetched locally at runtime) |

## Attribution Note

All third-party artifacts are credited by their public repository/artifact identifier and upstream license above. Every report in `rai-lab` that references `bpe-64k-ro70` links back to this file for provenance.
