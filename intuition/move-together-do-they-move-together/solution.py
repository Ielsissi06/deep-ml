import numpy as np

def together(xs, ys):
    # xs, ys: two lists of the same length, e.g. hours studied and test scores
    # return one number: how much they move together
    avghours = np.mean(xs)
    shours = np.std(xs)
    avgscore = np.mean(ys)
    sscore = np.std(ys)
    sum = 0
    for hour,score in zip(xs,ys):
        sum += (hour - avghours)*(score - avgscore)
    return (sum / len(xs)) / (shours*sscore)