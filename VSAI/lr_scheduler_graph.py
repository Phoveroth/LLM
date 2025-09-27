import math
import numpy as np
import matplotlib.pyplot as plt
from VSAIConfig import *
config = GPTConfig()

def lr_change(step, warmup_steps, total_steps, reset_steps, min_lr_mult):
    if step > total_steps:
        return min_lr_mult

    # Linear Warmup
    if step < warmup_steps:
        return step / warmup_steps

    # Warm Restarts
    cycle = int(math.log2(((step - warmup_steps) // reset_steps) + 1))
    if cycle == int(math.log2(((total_steps - warmup_steps) // reset_steps) + 1)):
        return min_lr_mult
    reset_steps_scaled = reset_steps * (2 ** cycle)
    progress = (step - warmup_steps - reset_steps * (2 ** cycle - 1)) / reset_steps_scaled

    # Cosine Annealing
    return (0.5 * (1 + math.cos(math.pi * progress))) * (1 - min_lr_mult) + min_lr_mult

def main():
    # Parameters
    steps = np.arange(config.total_steps)

    # Apply lr_change for each step
    learning_rates = np.array([lr_change(step, config.warmup_steps, config.total_steps, config.reset_steps, config.min_lr/config.max_lr) for step in steps])

    # Plot the learning rate curve
    plt.plot(steps, learning_rates)
    plt.xlabel('Step')
    plt.ylabel('Learning Rate Multiplier')
    plt.title('Learning Rate Schedule')
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    main()