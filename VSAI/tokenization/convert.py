import tokenizer as tokenizer
import pickle
import os
from multiprocessing import Pool, cpu_count

l = len(os.listdir("C:/Users/ardad/Desktop/Encoding/encoded"))

tk = tokenizer.Tokenizer("wiki20k")

""" for i, title in enumerate(os.listdir("C:/Users/ardad/Desktop/Encoding/encoded")):

    with open("C:/Users/ardad/Desktop/Encoding/encoded/" + title, "r", encoding="utf-8") as file:
        text_ids = file.read()

    ids = list(map(int, text_ids.split(" ")[:-1]))

    with open("C:/Users/ardad/Desktop/VSAI/wikipedia_texts/real_texts/" + title, "r", encoding="utf-8") as file:
        text = file.read()

    print(f"{i} / {l}")

    if (tk.decode(ids) != text):
        print("!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!False")
    else:
        with open("C:/Users/ardad/Desktop/VSAI/wikipedia_texts/texts_encoded/" + title[:-4], "wb") as file:
            pickle.dump(ids, file) """

def count_func(cpu_id):
    a = 0
    count = 0
    begin = cpu_id * (l // 16)
    if cpu_id == 15:
        end = l
    else:
        end = (cpu_id+1) * (l // 16)

    for i, title in enumerate(os.listdir("C:/Users/ardad/Desktop/VSAI/wikipedia_texts/texts_encoded/")):

        if i < begin:
            continue
        if i >= end:
            break

        if i % 1000 == 0:
            print(f"{a} / 10 -- ID: {cpu_id}")
            a += 1

        with open("C:/Users/ardad/Desktop/VSAI/wikipedia_texts/texts_encoded/" + title, "rb") as file:
            ids = pickle.load(file)

        """ if ids.count(20477) != 0:
            ids = [x for x in ids if x != 20477]

            with open("C:/Users/ardad/Desktop/VSAI/wikipedia_texts/texts_encoded/" + title, "wb") as file:
                pickle.dump(ids, file) """

        count += ids.count(20477)
    
    return count


def main():

    count = 0

    with Pool() as pool:
        results = pool.map(count_func, range(16))

    for c in results:
        count += c

    print(count)

if __name__ == "__main__":
    main()