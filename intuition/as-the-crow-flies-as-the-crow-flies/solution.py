import math

def distance(a, b):
    sum = 0
    for x, y in zip(a, b):
        sum += (y - x) ** 2

    return math.sqrt(sum)