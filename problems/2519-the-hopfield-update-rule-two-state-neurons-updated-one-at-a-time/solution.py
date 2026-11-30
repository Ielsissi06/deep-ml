def async_update(T, V, order, U=None):
    """Apply Hopfield's update rule to the neurons in `order`, one at a time; return (state, flips)."""

    finalState = V.copy()
    if U is None:
        U = [0] * len(V)
    numFlips = 0

    for x in order:
        totalInput = 0
        for y in range(len(V)):
            if y == x:
                continue
            totalInput += T[x][y] * finalState[y]
        if totalInput > U[x]: 
            if finalState[x] == 0: numFlips += 1
            finalState[x] = 1
        elif totalInput == U[x]: finalState[x] = finalState[x]
        else: 
            if finalState[x] == 1: numFlips += 1
            finalState[x] = 0

    return (finalState, numFlips)
