# Earshot-1 · experimental naturalness predictor

Earshot-1 ranks short takes of the same sentence. It runs the frozen [Dialog-DCN-1 1.7B](dcn.md) audio encoder and learns 2,049 parameters from human ratings. The encoder produces a sequence of 1,024 values per frame. A linear layer reads the mean and standard deviation of each value over time. The language model is loaded by the DCN runtime but never queried. No Jev weights, private recordings or private answers enter training.

[Independent Spanish and Taiwan Mandarin tests](transfer.md) found little evidence for reliable selection within a voice or for a preference advantage in Mandarin. Treat the English results below as specific to this dataset.

## Does it help?

On [LJS-MOS-120](https://huggingface.co/datasets/stefantaubert/ljs-mos-120), correctness means the higher predicted score went to the take with the higher mean human naturalness rating. Human ties are excluded. The generator baseline always prefers the system with the higher average rating on training sentences, without hearing either clip.

| Held-out comparisons | Earshot-1 | UTMOS22 | Generator baseline |
|---|---:|---:|---:|
| Synthetic only | 238/342 (69.6%) | 205/342 (59.9%) | 244/342 (71.3%) |
| Including human recordings | 560/692 (80.9%) | 519/692 (75.0%) | 566/692 (81.8%) |

For synthetic pairs the estimated improvement over UTMOS is 9.6 percentage points (95% paired sentence bootstrap interval +1.4 to +18.3). Against the generator baseline the interval spans zero (−6.4 to +2.9 points). These intervals resample saved predictions, without retraining.

A separate stress test excluded both compared generators from training as well as the evaluation sentences. The three pair-specific models per fold scored 64/112, 88/115 and 95/115, totaling 247/342. This uses different fits from the table.

**Keep this advisory.** The dataset covers a single English voice. Within individual synthetic systems, across sentences, correlations with human scores are weak (Pearson r 0.17–0.24). There are no repeated takes of the same sentence from one system. We need that test on new voices before using the model to select retries.

## Run locally

Prepare the [pinned DCN bundle](dcn.md) and train the head below. Use a trusted head file. Run from the checkout on Apple silicon.

```sh
python3 -m earshot.earshot1 --dcn "$HOME/earshot-dcn" \
  --head local/earshot1/earshot1.npz take-a.wav take-b.wav
```

The network-blocked worker loads once for the batch. Supply 1–30 seconds of nonsilent speech per file. JSON preserves input order. Higher `naturalness` is preferable. Scores can fall outside the training scale and carry no calibrated pass threshold. This command is separate from automatic gates.

## Reproduce

Start with the [speech validation data and UTMOS baseline](../validation/README.md#reproduce-specialist-results). Use a fresh output folder for each encoder version. Run from the repository root with NumPy available in the training interpreter.

```sh
B="$HOME/earshot-dcn"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1 TOKENIZERS_PARALLELISM=false
PYTHONPATH="$PWD" /usr/bin/sandbox-exec -p '(version 1)(allow default)(deny network*)' \
  "$B/dcn/bin/python" -B tools/extract_earshot1.py "$B" local/validation03 local/earshot1/features
python3 tools/train_earshot1.py local/validation03/report local/earshot1
```

Sorted sentence IDs cycle through five folds. Each fold holds out all four versions of 24 sentences. Feature standardization, ridge regression (normalized linear kernel, penalty 0.2) and generator means use the other 96 sentences. The UTMOS scores only enter evaluation. The training tool saves out-of-fold predictions in `evaluation.npz` and refits `earshot1.npz` on all 480 recordings for local use. Scoring the training recordings with the final head cannot reproduce held-out accuracy.

## Terms

Earshot source remains MIT. The Earshot-1 LJS v1 head by Earshot contributors is offered for non-commercial use under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Credit the authors, identify changes and share adaptations under the same terms. This applies to our head only. The upstream DCN model retains its Apache 2.0 terms and notices. The LJS-MOS-120 dataset card lists MIT. No weights or recordings are bundled.
