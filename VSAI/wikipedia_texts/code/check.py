import os
import sys
import re

def sanitize_filename(name):
    return re.sub(r'[\\/*?:"<>|]', "_", name)

with open("wikipedia_texts/titles.txt", "r", encoding="utf-8") as file:
    titles = file.read().split("\n")

total_length = len(titles)
length = total_length // 16

cpu_titles = []

for i in range(16):
    cpu_titles.append(titles[length * i : length * (i+1)])

    sanitized = []
    for j in range(len(cpu_titles[i])):
        cpu_titles[i][j] = sanitize_filename(cpu_titles[i][j])

real_texts = os.listdir("wikipedia_texts/real_texts")

a = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
for i, title in enumerate(real_texts):
    if (i % 1000) == 0:
        print(f"{(i*100)/len(real_texts):.2f}%")
    for i in range(16):
        if title in cpu_titles[i]:
            a[i] += 1

print(a)