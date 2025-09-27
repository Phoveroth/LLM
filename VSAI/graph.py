import matplotlib.pyplot as pp
import numpy as np

val = []
train = []

with open("logs/log.log", "r") as file:
    for line in file:
        try:
            if line.index("Validation Loss: ") != None:
                val.append(float(line[17:25]))
        except:
            if line.index(", Loss: ") != None:
                train.append(float(line[line.index(", Loss: ")+8:line.index(", Loss: ")+14]))

print(len(val))
print(len(train))

train_x = []
val_x = []

for i in range(len(train)):
    train_x.append(i*20)

for i in range(len(val)):
    val_x.append(i*100)

pp.plot(train_x, train)
pp.plot(val_x, val)
pp.show()