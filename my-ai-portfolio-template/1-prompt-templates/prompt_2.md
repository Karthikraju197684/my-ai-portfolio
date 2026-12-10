# Prompt 01: prompt_structure

**Task:** Text summarization

## Weak prompt (before)
```
 summarize the text below - <content in transformer architecture : source - wikipedia> 
```

## Improved prompt (after)
```
Summarize the text below

CONSTRAINTS :
 - Maximum of 60 words
 - Exactly 3 bullet points
 - Include technical jargons
 - Do not add facts or citations that are not in the text

TONE : EXPLAIN IN A FORMAL MANNER

TEXT : In deep learning, the transformer is a family of artificial neural network architectures based on the multi-head attention mechanism, in which input data such as text, images, or audio is converted to a sequence of numerical representations called tokens, and each token is converted into a vector through an embedding layer.[1] At each layer, each token is then contextualized within the scope of the context window with other (unmasked) tokens via a parallel multi-head attention mechanism, allowing the signal for key tokens to be amplified and less important tokens to be diminished. Because self-attention is permutation-equivariant, transformers typically add static or learned positional encodings to capture token order.[1] Causal masking also provides an implicit positional signal.[2]
Because transformers do not process tokens one at a time, their computations can be parallelized across sequence positions during training more readily than those of recurrent neural networks like long short-term memory (LSTM).[3] Later variations have been widely adopted for training large language models (LLMs) on large (language) datasets.[citation needed ]
The original version of the transformer architecture was proposed in the 2017 paper "Attention Is All You Need" by researchers at Google.[1] The predecessors of transformers were developed as an improvement over previous architectures for machine translation,[4][5] but have found many applications since. They are used in large-scale natural language processing, computer vision (vision transformers), reinforcement learning,[6] audio,[7] multimodal learning, robotics,[8] and playing chess.[9] It has also led to the development of pre-trained systems, such as generative pre-trained transformers (GPTs).[10]
```

## Scores (1 to 5)
| Tool | Version | Relevance | Format | Tone | Accuracy |
|------|---------|-----------|--------|------|----------|
| ChatGPT | before |  |  |  |  |
| ChatGPT | after |  |  |   |   |
| Gemini | before | 5 | 4 | 4 | 5  |
| Gemini | after |  5 | 4  | 5   | 5 |
| Claude | before |  |  |  |  |
| Claude | after |  |  |  |  |
| Copilot | before |  |  |  |  |
| Copilot | after |  |  |  |  |

## Failure observed

Before prompt engineering , the response is attending to the previous prompt templates in the current conversation
## Change made

## Result after change
Improved / No change / Worse

## Honest conclusion
