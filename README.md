# EEG Left vs Right Fist Decoder

## What this is

This project uses EEG recordings from the public PhysioNet EEG Motor Movement/Imagery dataset to predict whether a person is opening and closing their left fist vs their right fist. I used a CSP and LDA decoder and tested it on each of 30 subjects.

## How to run it

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python 02_multi_subject.py
```

The first run downloads the data, which takes several minutes. The script prints each subject's accuracy and saves `accuracy_by_subject.png`.

## Results

The decoder yielded an average accuracy rate of 63% (standard deviation 13%) for 30 subjects with the final setup. 23 of 30 subjects were above 0.5 (coin flip) and 15 were above 0.6.

Method:

- Runs 3, 4, 7, 8, 11, and 12, which include both real and imagined movement of the fists
- Filter: 8-30 Hz
- Window: 1-3 seconds after the cue
- Sensors: 15 motor-area sensors
- CSP: 6 components, followed by LDA
- Evaluation: 5-fold cross-validation, run separately for each subject

There are about 90 trials per subject, so individual scores are noisy and vary a lot from person to person.

![Accuracy by subject](accuracy_by_subject.png)

### Comparing classifiers

I compared LDA, Logistic regression, and SVM. I predicted LDA would be most accurate because I only have about 90 trials per subject which is a relatively small sample size. I kept everything the same (same data, CSP with 6 components) and swapped only the final classifier, running all 30 subjects. `03_compare_classifiers.py` runs this and saves `classifier_comparison.png`.

| Classifier | Average accuracy | Std dev | Subjects above 0.6 |
|---|---|---|---|
| LDA | 63% | 13% | 15 |
| Logistic regression | 64% | 13% | 18 |
| SVM | 63% | 13% | 16 |

The three methods are within one point of each other and are basically tied.

![Classifier comparison](classifier_comparison.png)

## What I learned

- The results vary a lot depending on the subject which is why even though I'm testing different methods of decoding, there's a general trend with the 3 bars moving together based on the subject. The results vary from 50% to above 90%.
- I changed two settings of the LDA decoder at once early on, so I couldn't tell which one helped improve the accuracy. Now, I make sure to change one thing at a time and then run the decoder.
- Swapping the classifier (LDA, logistic regression, SVM) changed the average by less than 1 point.
- Adding real-movement runs gave me double the trials, but the decoder may partly be using muscle activity there.

## What's next

Next, I want to test across new subjects and move toward real-time decoding.

## Data and citations

This project uses the EEG Motor Movement/Imagery Dataset, which is available under the Open Data Commons Attribution License v1.0.

- Schalk, G. (2009). EEG Motor Movement/Imagery Dataset (version 1.0.0). PhysioNet. https://doi.org/10.13026/C28G6P
- Schalk, G., McFarland, D.J., Hinterberger, T., Birbaumer, N., Wolpaw, J.R. (2004). BCI2000: A General-Purpose Brain-Computer Interface (BCI) System. IEEE Transactions on Biomedical Engineering 51(6):1034-1043.
- Pollard, T., Moody, B. E., Lehman, L., Gow, B., Fernandes, C., Xie, C., Johnson, A., Mark, R. G., & Heldt, T. (2026). PhysioNet as a global platform for biomedical research. Nature Health. https://doi.org/10.1038/s44360-026-00096-z