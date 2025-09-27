from multiprocessing import Pool, cpu_count
import pickle
from tokenization import tokenizer

def tk_add():
    tk = tokenizer.Tokenizer("wiki16k")

    with open("real.txt", "r", encoding="utf-8") as f:
        text = f.read()

    if __name__ == "__main__": tk.train_add(text, 4096, "wiki16k", True)

    tk.store("wiki20k")

    with open("new.txt", "w", encoding="utf-8") as f:
        for i in range(len(tk.vocab)):
            f.write(f"{i}: {tk.decode([i])}\n")

def tokenize_part():
    tk = tokenizer.Tokenizer("wiki20k")

    """ with open("real.txt", "r", encoding="utf-8") as f:
        text = f.read()

    text = text[int(len(text) * 0.8):int(len(text) * 0.802)] """
    text = input(".")
    text_ids = tk.encode(text, progress=True, finish=True)

    with open("mystery2.txt", "w", encoding="utf-8") as file:
        for i in text_ids:
            file.write(f"{tk.decode([i])}|")


def decode_chunk(cpu_id):
    tk = tokenizer.Tokenizer("wiki16k")
    
    with open("realid_chunks+wiki16k", "rb") as f:
        a = pickle.load(f)

    my_lenght = len(a)//cpu_count()

    if cpu_id == cpu_count() - 1:
        my_part = a[cpu_id * my_lenght:]
    else:
        my_part = a[cpu_id * my_lenght:(cpu_id + 1) * my_lenght]

    b = ""
    for i, n in enumerate(my_part):
        b += tk.decode(n)
        if cpu_id == 0: print(f"{i*100/(len(a)//cpu_count()):.2f}%")
    
    return b

def multithreaded_decode():
    with Pool() as pool:
        results = pool.map(decode_chunk, range(cpu_count()))

    text = ""
    for a in results:
        text += a

    print(type(text))

    with open("real.txt", "r", encoding="utf-8") as f:
        ttext = f.read()
    
    print(text == ttext)

if __name__ == "__main__":
    tokenize_part()