import numpy as np

def matrixmul(a:list[list[int|float]],
              b:list[list[int|float]])-> list[list[int|float]]:
    npa = np.array(a)
    npb = np.array(b)
    rowsa, colsa = npa.shape
    rowsb, colsb = npb.shape
    if colsa != rowsb: return -1
    else: return npa @ npb