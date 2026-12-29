# Models

| System of the paper | What is here | Size |
|---|---|---|
| PCFG | `pcfg/pcfg_grammar.txt`: the probabilistic grammar read off the 2,400 training trees (1,006 productions with their probabilities) | 31 kB |
| Qwen3-1.7B, fine-tuned | `qwen3_lora_adapter/`: the LoRA adapter of epoch 3, which was selected on the validation data and used for the test run (rank 16, alpha 32); the base model is `Qwen/Qwen3-1.7B` | 70 MB |
| Neural parser, CharLSTM | not included: each checkpoint has about 305 MB, above the 100 MB file limit of this host | |
| Neural parser, Glot500 | not included: each checkpoint has about 2.2 GB | |
| Sequence labeller, Glot500 | not included: the checkpoint is above the 100 MB file limit of this host | |
| GPT-4.1 | no weights: the model is used through its API with 40 in-context examples and is not fine-tuned | |

The outputs of every system, including those whose checkpoints are too large for this repository, are in `outputs/`,
and `code/score_outputs.py` reproduces their scores. The training settings of all systems are in the appendix of the
paper (table "Configuration of the parsing systems"), and `training/` holds the code.

The adapter loads with the `peft` library:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-1.7B")
model = PeftModel.from_pretrained(base, "models/qwen3_lora_adapter")
```
