from multiprocessing import Pool, cpu_count
import tokenizer as tokenizer
import time
import pickle
import os

def encode_chunk_multiple(cpu_id, my_texts):
    tk = tokenizer.Tokenizer("wiki20k")

    start_time = time.perf_counter()

    for i, title in enumerate(my_texts):

        text_path = "wikipedia_texts/real_texts/" + title
        with open(text_path, "r", encoding="utf-8") as file:
            text = file.read()

        encoded_ids = tk.encode(text, False, cpu_id, False)

        print(f"ID: {cpu_id:>2}, {text == tk.decode(encoded_ids)}, {i:>5}/{len(my_texts)} -> {i*100/len(my_texts):.2f}%, {title}")

        encoded_path = "wikipedia_texts/texts_encoded/" + title[:-4]
        with open(encoded_path, "wb") as file:
            pickle.dump(encoded_ids, file)

        if i == 9:
            print(f"-------------------------------------------- ID: {cpu_id}, 10 in {time.perf_counter() - start_time:.1f} Seconds")

    return

def main_multiple():
    start_time = time.perf_counter()

    full_titles = os.listdir("wikipedia_texts/real_texts")
    length = len(full_titles) // cpu_count()

    print(f"Total Texts: {len(full_titles)}")

    with Pool() as pool:
        args = [(cpu_id, full_titles[length * cpu_id : length * (cpu_id+1)]) for cpu_id in range(cpu_count())]
        results = pool.starmap(encode_chunk_multiple, args)

    end_time = time.perf_counter()
    print(f"Encoding Finished in {end_time - start_time:.2f} seconds")

def deletefiles():
    delete = 0
    for filename in os.listdir("wikipedia_texts/texts_encoded"):
        file_path = os.path.join("wikipedia_texts/texts_encoded", filename)
        if os.path.isfile(file_path):
            os.remove(file_path)
            delete += 1
    print(f"{delete} Files Deleted")

if __name__ == "__main__":
    print("başlıyo lil vro")
    #main_multiple()

    tk = tokenizer.Tokenizer("wiki20k")

    with open("wikipedia_texts/real_texts/Golodomor.txt", "r", encoding="utf-8") as file:
        text = file.read()

    print(tk.encode(text))