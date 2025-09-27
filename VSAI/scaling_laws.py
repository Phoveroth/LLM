import math

vocab = 20000
batch_size = 32
time_size = 16
n_embd = 128
n_layer = 8
n_head = 8
epoch = 11700

def Limited(optimal, loss, limited):
    if limited == "params":
        a = 0.076
    elif limited == "data":
        a = 0.095
    elif limited == "compute":
        a = 0.050
    return optimal * loss ** (-1/a)

print(Limited(8.8 * 10 ** 13, 1, "params"))