# Small Transformer transfer tests

These two fixed-budget experiments ask whether the EMA-centered AdamW intervention transfers to character prediction and sentence classification. Both tasks are secondary. The primary language metric is held-out cross-entropy in natural units per character, with lower values preferred. The classification metric is held-out binary accuracy, with higher values preferred. Report paired differences as orbital minus AdamW. An accuracy of 0.70 means 70%.

## Reproduction

Use the repository's locked Python environment from the repository root.

~~~powershell
python experiments/optimizers/orbital/language.py --smoke
python experiments/optimizers/orbital/language.py
~~~

The first command uses only training examples for a three-update CPU check of each task and arm. It writes no results. The second runs both experiments serially on CUDA. Append one of the following options to the second command to run a single task.

- `--task language`
- `--task classification`

First use retrieves two small data files over HTTPS. The runner checks size and SHA-256 on download and cache hits. It reads only the named text members of the ZIP in memory. Both source files stay in the ignored `data-local/` directory.

The output directory is `experiments/optimizers/orbital/results/language/<task>/`. Each arm and seed has one atomic JSON record with configuration, input fingerprints, environment, metrics and epoch trace. Rerunning skips completed matching records and stops on a configuration conflict. A CUDA memory failure is recorded under `results/failures/` and retried once. Aggregate with the full experiment suite using `python experiments/optimizers/orbital/summarize.py` after the synthetic results are available.

## Data and evaluation

| Property | Next character | Sentiment |
|---|---|---|
| Corpus | [Karpathy's Tiny Shakespeare](https://github.com/karpathy/char-rnn/blob/370cbcd448eb7daf32f21a6be560b70e0b33c4e3/data/tinyshakespeare/input.txt) | [Kotzias, Sentiment Labelled Sentences, UCI (2015)](https://doi.org/10.24432/C57604) |
| Input | 1,115,394 ASCII characters | 3,000 labeled sentences from Amazon, IMDb and Yelp |
| Split | Contiguous 80%, 10%, 10% of the text before windowing | Deduplicate first, then shuffle once with a CPU generator seeded 9103 and split 80%, 10%, 10% |
| Train / validation / test | 13,942 / 1,742 / 1,742 sequences | 2,383 / 298 / 298 sentences |
| Vocabulary | 65 distinct training characters | 4,469 training tokens plus padding and unknown |
| Context | 64 characters, causal attention | First 32 tokens, bidirectional attention and masked mean pooling |
| Parameters | 46,081 | 321,922 |
| Training budget per seed and arm | 3 epochs, batch 128, 327 updates | 8 epochs, batch 64, 304 updates |
| Primary field | `test_loss` | `test_acc` |

Each language window uses 64 inputs to predict 64 successive characters. The input stride is 64, so targets do not overlap. Incomplete tails are dropped inside each partition. Context resets at window boundaries. The test covers 111,488 predictions. Divide the mean loss by $\log 2$ for bits per character, also recorded. Language accuracy measures top-one character prediction.

Sentiment labels follow [Kotzias, Denil, de Freitas and Smyth (2015)](https://datalab.ics.uci.edu/papers/kdd2015_dimitris.pdf). The [UCI dataset](https://archive.ics.uci.edu/dataset/331/sentiment+labelled+sentences) is distributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The runner case-folds the text, groups word characters and apostrophes into tokens, and keeps other nonspace punctuation as separate tokens. After truncation, 21 repeated inputs collapse into earlier rows with the same labels. No encoded sentence is shared across partitions. Padding is excluded from both key attention and pooling. This split mixes the three source domains. It does not test transfer to an unseen domain.

## Fixed comparison

Both models use one pre-normalized Transformer block with width 64, four attention heads, learned positional embeddings, a GELU feed-forward layer of width 128, residual connections, final layer normalization and a linear head. There is no dropout, augmentation, pretraining, early stopping or hyperparameter search. All parameters use AdamW defaults for moments and epsilon, weight decay 0.01 and an initial learning rate of 0.002 with epoch-wise cosine decay. The orbital arm imports the [same options as the image comparison](../../experiments/optimizers/orbital/training.py), including post-scaling in normalized units, EMA 0.95, strength 0.25 with step-wise cosine decay, budget decay 0.99 and maximum gain 2.

Each arm uses seeds 20–24 with an initialization offset of 1100 for language and 1300 for classification. A separate device generator uses the initialization seed plus 1000 for epoch permutations. The two arms share initial conditions and minibatch order within each pair. Even seeds run AdamW first. Odd seeds reverse the order. CUDA training uses BF16 autocast with FP32 parameters. Evaluation disables autocast and permits TF32 matrix products. Hardware-dependent arithmetic can limit bitwise repeatability.

An epoch records the training mean, largest batch loss, validation loss, validation accuracy and cumulative seconds. Nonfinite training or validation loss, or any batch loss above 10,000, flags divergence at the epoch boundary. Only a completed model is scored on the test set, using the final epoch regardless of validation rank. Nonfinite test or clean training loss also flags divergence. Finite poor results remain in the comparison. Time includes training, validation and optimizer steps, and excludes downloading, model initialization and final scoring. Throughput counts sequences or sentences per second. Peak allocated CUDA memory includes the resident splits. The optimizer-state byte count sums persistent state tensors.

Five paired seeds capture variation across training runs on one fixed split. They cannot measure uncertainty across independent corpora. These small, short runs cannot establish scaling to modern language-model training. Treat both tasks as exploratory checks of the frozen intervention.
