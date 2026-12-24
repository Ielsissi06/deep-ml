def effect(paths):
    # paths: every route from the input to the output,
    #        each a list of its stages' rates, in order
    # return how much the output moves per 1 unit of nudge at the input
    val = 0
    for step in paths:
        chain = 1
        for i in range(len(step)):
            chain *= step[i]
        val += chain
    return val
