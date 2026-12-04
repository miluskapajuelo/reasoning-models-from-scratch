# Reasoning Models From Scratch: My Notes

My notes and code from working through Sebastian Raschka's *Build a Reasoning Model (From Scratch)*. The official code repository is [rasbt/reasoning-from-scratch](https://github.com/rasbt/reasoning-from-scratch). It is included here as a submodule.

## Chapter 1: Understanding reasoning models findings

### 1. What "reasoning" means for an LLM

- Reasoning is the model **producing intermediate steps** before its final answer.
- This style of step-by-step output is called **chain of thought (CoT)**. The term also refers to a prompting technique that guides a model to reason step by step.
- Text is generated **one token at a time**. Each new token is appended to the sequence and fed back in as input for the next step. Standard LLMs and reasoning models use this same decoding loop.
- A **token** is a small unit of text: a full word, part of a word, or punctuation, depending on how the tokenizer splits the text.

### 2. How LLMs are built

- **Pretraining** on massive datasets makes LLMs highly capable. They show **emergent properties**, meaning they can do tasks they were never explicitly trained for, such as translation and code generation.
- The pretrained model is the **base model** for **post-training**, which has two main techniques:
  - **Supervised fine-tuning (SFT)**, also called instruction tuning.
  - **Preference tuning**, which teaches the model to respond to user queries in ways people prefer.
- **RLHF** (reinforcement learning with human feedback) is one specific way to do preference tuning. It uses human evaluations or rankings of model outputs as the reward signal.

### 3. RL for reasoning vs. RLHF

| | RL for reasoning | RLHF |
|---|---|---|
| Reward signal | Explicit reward for correctness | Human rankings of responses |
| Example | Rewarding correct mathematical proofs | Ranking answers by how helpful or appropriate they are |
| Goal | Get the right answer | Align with human standards and subjective preferences |

### 4. Pattern matching vs. logical reasoning

- LLMs generate text continuations that are **statistically consistent** with what they saw during training. They have learned **statistical regularities**, not explicit rules.
- **Pattern matching** completes text based on learned correlations. **Logical reasoning** reaches conclusions systematically by applying rules. It depends on intermediate steps and on noticing contradictions or implications.

| | Classic logical reasoning | Current LLM reasoning |
|---|---|---|
| Nature | **Deterministic**: same facts and same steps always give the same conclusion | **Probabilistic**: one token at a time, based on statistical patterns |
| Guarantees | Logically consistent | No guarantee of logical consistency |
| How it works | Rules and heuristics written by people | Decision patterns learned from data, flexible at scale |

- Humans reason by consciously manipulating concepts, understanding abstract relationships intuitively, and generalizing from a few examples. LLMs learn patterns from huge amounts of text.
- *Heuristics* are simple decision rules that give a good-enough answer quickly, without guaranteeing an optimal one.

### 5. When reasoning models are worth it

- **Useful for** complex tasks, especially agent systems that need task decomposition, planning and choosing which tools to use.
- **Not needed for** simpler tasks such as summarization, translation or knowledge-based question answering.

### 6. The book's roadmap

Start with a conventional LLM → learn to evaluate its reasoning → improve it with **inference techniques** → improve it with **training techniques**.

## Chapter 2: Generating text with a pre-trained LLM findings

### 1. Why compute matters

- **DeepSeek V3**, the base checkpoint for the DeepSeek R1 reasoning model, was trained on **2,048 NVIDIA H800 GPUs** for about **11 weeks**, at an estimated cost of **US$5.5 million**. It is one of the few recent models with a fully transparent compute disclosure.
- The DeepSeek V3 technical report lists about **2.8 million H800 GPU-hours** for the full training run, which used **14.8 trillion training tokens**.
- Energy use was roughly **620 MWh**, about what an average American household uses in **55 years**.
- Training is not the only expensive part. **Applying reasoning techniques is also computationally intensive**, which is why efficient inference matters throughout the book.

### 2. Tokenization

- Every prompt, reasoning trace and generated answer has to be turned into **token IDs** before the model can process it.
- The tokenizer's **encode** method turns text into token IDs. Its **decode** method turns the model's output token IDs back into text. My [tokenizer.py](tokenizer.py) runs this round trip.

![Tokenizer encode and decode around the LLM](images/ch02-tokenizer-encode-decode.png)
*Figure from* Build a Reasoning Model (From Scratch), *chapter 2.*

- The tokenizer uses **byte pair encoding (BPE)**, a subword method. Common words get their own token, and rare words are split into smaller subword units, so the tokenizer can represent any word.
- The **Qwen3Tokenizer** has a vocabulary of about **151,000 tokens**.

Vocabulary size is a trade-off:

| | Larger vocabulary | Smaller vocabulary |
|---|---|---|
| Model size | Bigger, because the embedding and output layers have one row per token | Smaller |
| Tokens per text | Fewer | More, so input sequences are longer and need more processing time and resources |

### 3. The model: Qwen3 0.6B base

- After the tokenizer, the next step is loading the LLM with its **pretrained weights**. This base model is the starting point for the rest of the book: later chapters evaluate it, prompt it in different ways and eventually train it into a stronger reasoning model.
- PyTorch's printed summary of the model shows three main parts:

| Component | What it does |
|---|---|
| Embedding layer | Turns token IDs into vectors |
| 28 transformer blocks | Each has a **grouped-query attention** mechanism, a multilayer **feed-forward network** and normalization layers |
| Final linear output head | Produces a score for every token in the vocabulary |

### 4. How text generation works

- LLMs generate **one token at a time**. This is called **autoregressive text generation**.
- The full loop:
  1. Encode the prompt into token IDs.
  2. The model predicts the most likely next token.
  3. Append that token to the sequence and run the extended sequence through the model again.
  4. Repeat until a stopping condition is met.
  5. Decode the generated token IDs back into text.
- A **chat interface** is this same next-token prediction loop, wrapped in a conversation.
- For text generation, the model runs in **inference mode**, not training mode.
- **Tensors** are generalized matrices with *n* dimensions.
- The model's output scores are stored in **bfloat16**, a reduced-precision format that lowers memory use and makes LLM inference more efficient.

Choosing the next token:

| Function | Returns | Role in generation |
|---|---|---|
| `torch.max()` | The largest value in a tensor | Not used to pick tokens |
| `torch.argmax()` | The **index** (position) of the largest value | That index is the next token ID |

- Always picking the highest-scoring token with `argmax` is called **greedy decoding**. The book covers alternatives later.
- In my run, `argmax` returned token ID `20286`, which decodes to "Large", the first word of the answer.

### 5. Two meanings of "inference"

| | Neural network inference | Statistical inference |
|---|---|---|
| Meaning | Run a forward pass through a model whose parameters are already learned and fixed, and produce a prediction | Learn unknown information from data |
| In this book | What `generate_text_basic_stream` does: compute the next-token distribution and pick the next token | Not what happens during text generation |

At inference time, the model is simply a **fixed function**.

### 6. Making inference faster

- The book's code favors clarity over speed. Runtime still matters quickly, especially for long sequences, and real-world systems use engineering tricks to make inference efficient.
- The chapter covers two basic techniques:
  - **KV caching** stores intermediate representations (keys and values) so the model can reuse them for the next token instead of recomputing them for the whole sequence.
  - **Model compilation** (`torch.compile`) analyzes the model's computation graph and turns groups of operations into optimized kernels, which reduces Python overhead and other inefficiencies.
- The book's implementation balances memory use against speed, because **memory is the main bottleneck** for most readers.

![Book roadmap with the speed-up techniques in chapter 2](images/ch02-roadmap-speedup.png)
*Figure from* Build a Reasoning Model (From Scratch), *chapter 2.*

### 7. My benchmark: KV cache vs. torch.compile

**Setup:** Qwen3 0.6B base in bfloat16 on an Apple Silicon GPU (MPS), with greedy decoding. The prompt was "Explain large language models in a single sentence." and the model generated about 40 tokens (`max_new_tokens=100`). See [main.ipynb](main.ipynb).

| # | Experiment | Setup | Total latency | Throughput | Why |
|---|---|---|---|---|---|
| 1 | Baseline | `generate_text_basic_stream` + `model` | 1.93 s | 21 tokens/s | No cache and no compilation. For a short sequence (~40 tokens), recomputing everything in parallel on the GPU is fast and has little Python overhead. |
| 2 | KV cache only | `generate_text_basic_stream_cache` + `model` | 3.83 s | 10 tokens/s | In eager (uncompiled) mode, the Python overhead of creating, updating and concatenating cache tensors at every step outweighs the compute it saves on short sequences. |
| 3 | torch.compile only | `generate_text_basic_stream` + `model_compiled` | 1.02 s (warm) | 34 tokens/s | Compilation fuses operations and removes Python overhead: **1.6x faster** than the baseline. |
| 4 | KV cache + torch.compile | `generate_text_basic_stream_cache` + `model_compiled` | **0.71 s** (warm) | **58 tokens/s** | The best result. Compilation removes the cache-management overhead, and the cache avoids recomputing earlier tokens: **2.76x** the baseline throughput. |

"Warm" means the model had already been compiled. The first compiled call is slow because compilation happens then: **39.94 s** for experiment 3 and **70.14 s** for experiment 4. The warm numbers are the fastest of the runs after that.

**Key takeaways**

1. **A KV cache does not always make generation faster.** On a short sequence without compilation, its Python and memory-allocation overhead cut throughput from 21 to 10 tokens/s. The cache becomes essential as the context grows to hundreds or thousands of tokens.
2. **torch.compile and the KV cache work best together.** The combination reached 58 tokens/s (0.71 s): **2.76x the baseline throughput** and **63% lower latency** than the baseline's 1.93 s.
3. **Compilation has an upfront cost.** The first call took 40 to 70 seconds, so compiling only pays off when the model generates text many times.
4. **Measure on your own hardware.** These results come from one short prompt on an Apple Silicon GPU. Longer sequences or other hardware can give different results.

## Running the code

```bash
git clone --recurse-submodules https://github.com/miluskapajuelo/reasoning-models-from-scratch.git
cd reasoning-models-from-scratch
pip install -r requirements.txt
```

The Qwen3 model weights (`qwen3/*.pth`) are not in this repository because they are too large for GitHub. The notebook downloads them with `download_qwen3_small(...)`.
