import mne
from mne.datasets import eegbci
from mne.io import concatenate_raws, read_raw_edf
import matplotlib.pyplot as plt
import numpy as np

from mne.decoding import CSP
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score


def get_data(subject):
    #get the files
    paths = eegbci.load_data(subject, [3, 4, 7, 8, 11, 12]) #runs(4,8,12) where the subject is imagining open/close the left or right fist
    #added 3, 7, 11 (actually doing task) to get more training data

    #collect the files in a list
    raws=[]
    for path in paths:
        raw = read_raw_edf(path, preload=True)
        raws.append(raw)

    #join the three files into one recording
    raws = concatenate_raws(raws)

    #standardizes the electrode names
    eegbci.standardize(raws)

    #only include 8->30 Hz (alpha and beta waves)
    raws.filter(8,30)

    #find cues for when the fists opened/closed
    events, dictionary = mne.events_from_annotations(raws, event_id=dict(T1=2,T2=3))

    #for each cue, cut out the data from 1 sec before to 4 sec after, name the chunks left/right 
    chunks = mne.Epochs(raws, events, event_id=dict(left=2, right=3), tmin=-1, tmax=4, baseline=None, preload=True)

    #testing is shorter time window would yield more accurate decoder
    chunks.crop(tmin=1,tmax=3) #array shape is now [90,15,321]

    motor = ["FC3", "FC1", "FCz", "FC2", "FC4", "C3", "C1", "Cz", "C2", "C4", "CP3", "CP1", "CPz", "CP2", "CP4"]
    chunks.pick(motor) #picking only the brain's motor areas to reduce noise and improve accuracy

    X = chunks.get_data() #the data [90,15,321]
    y = chunks.events[:, 2] #left and right labels
    return X, y

X, y = get_data(1)
print(X.shape, y.shape)


#creating 2 machines: csp shrinks the data, lda guesses left/right
csp = CSP(n_components=6)
lda=LinearDiscriminantAnalysis()
pipeline = Pipeline([("CSP", csp), ("LDA", lda)])

score_list = []

for subject in range (1,31):
    X, y = get_data(subject)
    score = cross_val_score(pipeline, X, y, cv=5).mean()
    score_list.append(score)
    print(f"Subject {subject}: {score:.2f}")

average_score = np.mean(score_list)
spread = np.std(score_list)
print(f"Average Score: {average_score:.2f} Standard Deviation: {spread:.2f}")

#bar graph showing accurary by subject
plt.bar(range(1,31), score_list)
plt.axhline(0.5, linestyle="--") #dashed line at 0.5 (coin flip)
plt.ylim(0,1) #y range
plt.title("Accuracy by Subject")
plt.xlabel("Subject")
plt.ylabel("Accuracy")
plt.savefig("accuracy_by_subject.png") #will save as png to my eeg folder
plt.show()

clearly_above_chance = sum(s > 0.6 for s in score_list)
print(clearly_above_chance)