def fair_price(payouts, chances):
    # payouts: what each outcome pays, e.g. [100, 0]
    # chances: how likely each outcome is, e.g. [0.1, 0.9] (they add up to 1)
    # return what is fair to pay to play once
    sum = 0
    for pay, prob in zip(payouts, chances):
        if prob == 1: return pay
        sum += pay*prob
    return sum
