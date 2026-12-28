# Earshot 0.3.0 reliability study

**Use the current model for triage. Keep speech ratings and instrument labels out of automatic acceptance decisions.** An agent can process the recordings without a human in the loop. The decision to trust a score needs separate evidence for each task.

[Rerun instructions and specialist comparison](README.md)

The local Apple Silicon run used Earshot commit 4fdb0d9, Jev-Tiny revision 9d1c31040040095f59c4dd2d9c2b05c1be824ef6 and MLX float32. All 620 test inputs passed hash checks against the scored WAVs. Ten speech excerpts reuse human recordings from the speech study. 1,120 clip-task results required 1,840 model evaluations. Repeated answer orders are sensitivity checks, not independent samples.

## Agent decisions

| Task | Observations | Recommendation |
|---|---|---|
| Naturalness | 235/692 non-tied comparisons matched human preference (34.0%) | Do not promote, reject or optimize a voice with this score |
| Intelligibility rating | 266/646 matched (41.2%) | Do not substitute the five-level rating for a transcription test |
| Isolated digit choice | 49/60 correct. The same answer led in every order for 39 clips, of which 38 were correct | A promising flag for constrained tasks. Check on new speakers and confusable words before setting a threshold |
| Piano vs speech | General classification 20/20. The music preset identified 10/10 piano excerpts and returned no music for 9/10 speech excerpts | Trial as a routing hint only |
| Instrument family | 34/60 correct. Among 52 stable predictions, 21 were still wrong | Do not use automatically to tag or reject recordings |

## Human ratings of speech

[LJS-MOS-120](https://huggingface.co/datasets/stefantaubert/ljs-mos-120/tree/cfe4515a877847a6814d75675f460676d7b9a906) contains one English voice, 120 utterances and four versions of each. We averaged 6,320 approved ratings per dimension, excluding 33 rejected ratings per dimension. These are repeated assessments by 33 worker IDs. The 1–5 naturalness task used the stock Earshot preset. The 1–5 intelligibility task used a custom ordered question through the Score head. The stock overall quality prompt and phonetic contrasts such as pack/back were not assessed here.

| Measure | Naturalness | Intelligibility |
|---|---:|---:|
| Human mean | 3.76 | 4.52 |
| Earshot mean | 4.23 | 3.69 |
| Mean absolute error | 0.53 | 0.83 |
| Spearman rank correlation | −0.245 | −0.057 |
| 95% bootstrap interval | −0.335 to −0.155 | −0.155 to 0.044 |
| Human vs model preference agreement, 95% interval | 29.3–39.0% | 36.8–45.5% |
| Original strictly highest, humans | 91/120 | 50/120 |
| Original strictly highest, Earshot | 4/120 | 5/120 |

We compared each pair of renders of the same sentence by the sign of their mean score difference. We excluded exact human ties. The model rated each clip independently. Intervals resample the 120 sentence groups 2,000 times with seed 2026. They describe sentence variability in this dataset, not new speakers or new panels.

| Rendering | Human naturalness | Model naturalness |
|---|---:|---:|
| Original | 4.16 | 4.19 |
| WaveGlow resynthesis | 3.84 | 4.22 |
| Implicit duration TTS | 3.49 | 4.27 |
| Explicit duration TTS | 3.55 | 4.25 |

Across just the three synthetic conditions the model matched 143/342 non-tied naturalness comparisons (41.8%). Across all four conditions with a human gap of at least 0.5 points it matched 88/329 (26.7%). Inverting the model score is unjustified. Within each rendering condition rank correlation ranged from −0.101 to 0.066.

Averaging repeated votes by the same worker on the same clip before computing the mean produced correlations of −0.246 and −0.065. Splitting workers into two groups 500 times yielded median between-panel correlations of 0.50 and 0.11. Human intelligibility ratings clustered near the top of the scale, so even human panels had difficulty ranking these clips.

## Word recognition

The [Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1) uses speaker and digit labels. We took test index 0 for every digit from six speakers. Each trial offered a pair (zero/one, two/three, four/five, six/seven or eight/nine) plus unclear. We averaged all six permutations. Earshot gave seven unclear answers and four wrong words, including three instances of three heard as two. Per-speaker accuracy ranged from 5/10 to 9/10. Restricting to stable cases gave 97.4% accuracy at 65% coverage, leaving 21 unanswered. This is exploratory selection on the same sample, not a validated deployment threshold.

## Music

The references here are creator-supplied instrument labels and recording metadata. They support identification checks. They do not measure listener preference, musical quality or production quality.

[VSCO 2 Community Edition](https://github.com/sgossner/VSCO-2-CE/tree/52ceb8232052f43e60090dbdccc6eff7d0252ac2) provides CC0 isolated instrument samples. We selected 20 keys, 20 percussion and 20 orchestral samples by stratified random selection (seed 2026). Six cyclic rotations of the stock six choices gave the following top answers. The expected label was the most specific applicable family. The broader orchestral option can overlap with percussion.

| Source | Keys | Orchestral | Percussion | Guitar or bass |
|---|---:|---:|---:|---:|
| Keys | 16 | 4 | 0 | 0 |
| Orchestral | 6 | 13 | 1 | 0 |
| Percussion | 0 | 11 | 5 | 4 |

For a performance pilot, we used seconds 10–15 of the first ten [CC0 Open Goldberg Variations recordings by Kimiko Ishizaka](https://commons.wikimedia.org/wiki/Category:The_Open_Goldberg_Variations_by_Kimiko_Ishizaka_(album)) and the first five seconds of ten seeded human LJ Speech controls long enough to match. Wikimedia rate-limited further downloads. Each preset used four rotations. The general classifier stayed correct across all orders. The music preset changed winner on 7/20 clips. One speech excerpt was labelled singing or rap. This sample has a single pianist, a single speech voice and no positive examples of vocals or mixed music. Performance on those tasks is unknown.

## Checks and limits

Inputs were decoded to mono 16 kHz PCM16 with FFmpeg without loudness normalization. Jev received audio and candidate labels, never the correct choice or ratings. All clips were scored locally without model training or prompt tuning on the labels. Training-set overlap with Jev is unknown.

The [upstream fixture](https://huggingface.co/FunAudioLLM/Qwen-Audio-3.1-Jev-Tiny) gave 0.99783 for sea waves versus 0.9978 published. The ordered Score example gave 1.361945 on the authors’ 0–2 scale versus 1.3620 published when using their question ID. With Earshot’s default q1 ID the same test yielded 1.34584. These checks support implementation consistency for two examples only.
