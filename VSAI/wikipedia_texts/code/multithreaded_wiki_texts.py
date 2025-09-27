from multiprocessing import Pool, cpu_count
import wikipediaapi
import time
import os
import sys
import re

class WikiExtractor:

    def __init__(self):
        self.wiki_en = wikipediaapi.Wikipedia("Personal Project Use", "en")
        self.wiki_tr = wikipediaapi.Wikipedia("Personal Project Use", "tr")
        self.saved = []

    def extract(self, title, language):
        if title in self.saved:
            return
        
        if language == "tr":
            wiki_wiki = self.wiki_tr
        elif language == "en":
            wiki_wiki = self.wiki_en
        
        page = wiki_wiki.page(title)

        if not page.exists():
            return
        
        for i in range(10):
            if i == 9:
                first_link = None
                break

            first_link = list(page.backlinks.keys())[i]
            try:
                a = first_link.index(":")
                first_link = first_link[a+1:].replace("/", "")
            except:
                first_link = first_link.replace("/", "")
                
            if first_link in self.saved:
                continue

            f_page = wiki_wiki.page(first_link)

            if f_page.exists():
                break

        try:
            with open(f"wikipedia_texts/real_texts/{title}.txt", "w", encoding="utf-8") as f:
                f.write(page.text)
                self.saved.append(title)
        except:
            with open(f"wikipedia_texts/real_texts/{self.sanitize_filename(title)}.txt", "w", encoding="utf-8") as f:
                f.write(page.text)
                self.saved.append(title)

        if first_link is not None:
            try:
                with open(f"wikipedia_texts/real_texts/{first_link}.txt", "w", encoding="utf-8") as f:
                    f.write(f_page.text)
                    self.saved.append(first_link)
            except:
                with open(f"wikipedia_texts/real_texts/{self.sanitize_filename(first_link)}.txt", "w", encoding="utf-8") as f:
                    f.write(f_page.text)
                    self.saved.append(first_link)

    def delete_spaces(self):
        path = os.path.join(os.getcwd(), "wikipedia_texts")

        directory = os.listdir(os.path.join(path, "real_texts"))

        for i, filename in enumerate(directory):

            if i < 32000:
                continue

            with open(os.path.join(path, "real_texts", filename), "r+", encoding="utf-8") as file:
                text = ""
                for line in file:
                    if len(line) < 4:
                        continue
                    if line[:4] == "    ":
                        continue
                    text += line
                file.seek(0)
                file.write(text)
                file.truncate()

                if i % 1000 == 0:
                    print(f"{i*100/len(directory):.2f}% is done")

    def sanitize_filename(self, name):
        return re.sub(r'[\\/*?:"<>|]', "_", name)

    def test(self, title):
        page = self.wiki_en.page(title)

        print(page.text)

def arrange(titles, cpu_id, num):
    wiki_extractor = WikiExtractor()
    
    start_time = time.perf_counter()

    print(f"ID: {cpu_id}, Length: {len(titles)}")
    
    for i, title in enumerate(titles):

        if i == 9935:
            break

        if i < num:
            continue

        print(f"ID: {cpu_id}, Index: {i}")

        if i == 200:
            stop_time = time.perf_counter()
            print(f"ID: {cpu_id}, Length: {len(titles)}, Time: {stop_time - start_time}")

        wiki_extractor.extract(title, "en")

    print(f"ID: {cpu_id} is Finished")
    return 0

def main():

    with open("wikipedia_texts/titles.txt", "r", encoding="utf-8") as f:
        full_titles = f.read()
    full_titles = full_titles.split("\n")
    total_length = len(full_titles)
    length = total_length // cpu_count()

    array = [9935, 9935, 9935, 9935, 9935, 9935, 9935, 9935, 9935, 2649, 9935, 9935, 9935, 9935, 6727, 9935] #9935

    with Pool() as pool:
        args = [(full_titles[length * cpu_id : length * (cpu_id+1)], cpu_id, array[cpu_id]) for cpu_id in range(cpu_count())]
        results = pool.starmap(arrange, args)

if __name__ == "__main__":
    #main()

    wiki_extractor = WikiExtractor()

    wiki_extractor.delete_spaces()