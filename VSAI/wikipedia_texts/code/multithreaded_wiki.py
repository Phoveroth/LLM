from multiprocessing import Pool, cpu_count
import wikipediaapi
import time
""" 
218035
12113
18 1 hour
"""
def arrange(titles, cpu_id, step, parts):
    wiki_en = wikipediaapi.Wikipedia("Personal Project Use", "en")
    
    part_length = len(titles)//parts
    final = ""
    start_time = time.perf_counter()
    for i, title in enumerate(titles):

        if i < step * part_length:
            continue

        if i > (step + 1) * part_length:
            break

        if cpu_id + 1 == cpu_count() and i % 50 == 0:
            print(f"{(i*100/part_length)-100*step:.2f}%")

        if i == 200:
            stop_time = time.perf_counter()
            print(f"ID: {cpu_id}, Length: {len(titles)}, Time: {stop_time - start_time}, Step: {step}")

        page = wiki_en.page(title)

        if len(page.sections) < 2:
            continue

        if page.text.count('http') / len(page.text) > 0.01:
            continue

        if len(page.text) > 300:
            if "refer to:" in page.text[:200].lower():
                continue
        else:
            continue

        if len(page.text.split()) < 5000:
            continue
        
        final += title + "\n"

    print(f"ID: {cpu_id} is Finished, Step: {step}")
    return final

def main():

    with open("wikipedia_texts/titles.txt", "r", encoding="utf-8") as f:
        full_titles = f.read()
    full_titles = full_titles.split("\n")
    total_length = len(full_titles)
    length = total_length // cpu_count()

    total_steps = 251
    for step in range(total_steps):

        if step <= 249:
            continue

        print(f"-----------------------STEP {step} BEGINS-----------------------")

        with Pool() as pool:
            args = [(full_titles[length * cpu_id : length * (cpu_id+1)], cpu_id, step, total_steps) for cpu_id in range(cpu_count())]
            results = pool.starmap(arrange, args)

        final_titles = ""
        for title in results:
            if title == "":
                continue
            final_titles += title

        with open(f"wikipedia_texts/titles{step}.txt", "w", encoding="utf-8") as f:
            f.write(final_titles)

if __name__ == "__main__":
    main()