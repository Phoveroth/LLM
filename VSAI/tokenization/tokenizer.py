from multiprocessing import Pool, cpu_count
import time
import regex as re
import pickle
import os

GPT4_SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

real_usernames = {"eri", "pongo", "kutsanmisbebek", "citrusentropy",
                  "pelichu", "dainty", "dustytrash", "knight", "ardadsaw",
                  "atilyano", "snoppysmith", "uglycheeseballs", "fastcarsbadkids",
                  "bamboozled"}

def encode_chunk(cpu_id, text_chunks, tk_version):
    print(cpu_id)
    tk = Tokenizer(tk_version)
    temp_temp_ids = []
    single_lenght = len(text_chunks) // cpu_count()
    if cpu_id == cpu_count() - 1:
        text_chunks = text_chunks[cpu_id * single_lenght : ]
    else:
        text_chunks = text_chunks[cpu_id * single_lenght : (cpu_id + 1) * single_lenght]
    for i, chunks in enumerate(text_chunks):
        temp_temp_ids.append(list(tk.encode(chunks)))
        if cpu_id == (cpu_count()-1): print(f"Encoding {i*100/len(text_chunks):.2f}% Done")
    return temp_temp_ids

class Tokenizer:

    def __init__(self, version=None):
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        self.merges = {}
        self.compiled_pattern = re.compile(GPT4_SPLIT_PATTERN)
        self.path = os.path.dirname(os.path.abspath(__file__))
        self.temp_ids = list()
        self.version = ""
        if version:
            self.version = version
            self.load(version)
    
    def __merge(self, change, to):
        if isinstance(self.temp_ids[0], int):
            i = 0
            while i < len(self.temp_ids) - 1:
                if self.temp_ids[i] == change[0] and self.temp_ids[i + 1] == change[1]:
                    self.temp_ids[i:i+2] = [to]
                i += 1
        elif isinstance(self.temp_ids[0], list):
            j = 0
            while True:
                i = 0
                while True:
                    if i >= len(self.temp_ids[j]) - 1:
                        break
                    #print(f"i: {i} | j: {j} | len ids: {len(self.temp_ids)} | len ids[j]: {len(self.temp_ids[j])}")
                    if self.temp_ids[j][i] == change[0] and self.temp_ids[j][i + 1] == change[1]:
                        self.temp_ids[j][i] = to
                        self.temp_ids[j].pop(i + 1)
                    i += 1
                j += 1
                if j >= len(self.temp_ids):
                    break
    
    def __pair_counts(self, ids, counts=None):
        counts = {} if counts is None else counts
        for pair in zip(ids, ids[1:]):
            counts[pair] = counts.get(pair, 0) + 1
        return counts
    
    def __create_vocab(self):
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]

    def train(self, text, vocab_size, progress=False, display=False):
        start_time = time.perf_counter()
        num_merges = vocab_size - 256
        text_chunks = re.findall(self.compiled_pattern, text)
        self.temp_ids = [list(chunks.encode("utf-8")) for chunks in text_chunks]
        for i in range(num_merges):
            counts = {}
            for chunk_ids in self.temp_ids:
                counts = self.__pair_counts(chunk_ids, counts)
            most = max(counts, key=counts.get)
            new_id = 256 + i
            if display: print(f"Merge ({chr(most[0]) if most[0] < 256 else most[0]}, {chr(most[1]) if most[1] < 256 else most[1]}) to {new_id}")
            self.__merge(most, new_id)
            self.merges[most] = new_id
            if progress: print(f"Training {(i+1)*100/num_merges:.2f}% Completed - Merge Count: {counts.get(most)}")
        self.__create_vocab()
        end_time = time.perf_counter()
        training_time = end_time - start_time
        print(f"Training Finished in {training_time:.2f} seconds")
        return training_time

    def train_add(self, text, num, tk_version, progress=False, display=False):
        start_time = time.perf_counter()
        text_chunks = re.findall(self.compiled_pattern, text)
        self.temp_ids = self.__encode_multithreaded(text_chunks, tk_version)
        vocab_size = len(self.vocab)
        for i in range(num):
            counts = {}
            for chunk_ids in self.temp_ids:
                counts = self.__pair_counts(chunk_ids, counts)
            most = max(counts, key=counts.get)
            new_id = vocab_size + i
            if display: print(f"Merge ({chr(most[0]) if most[0] < 256 else most[0]}, {chr(most[1]) if most[1] < 256 else most[1]}) to {new_id}")
            self.__merge(most, new_id)
            self.merges[most] = new_id
            if progress: print(f"Training {(i+1)*100/num:.2f}% Completed - Merge Count: {counts.get(most)}")
        self.__create_vocab()
        end_time = time.perf_counter()
        training_time = end_time - start_time
        print(f"Training Finished in {training_time:.2f} seconds")
        return training_time

    def decode(self, ids, progress=False):
        start_time = time.perf_counter()
        tokens = []
        for idx in ids:
            if idx == 20478:
                tokens.append("\n\n\n".encode("utf-8"))
            else:
                tokens.append(self.vocab[idx])
        token = b"".join(tokens)
        text = token.decode("utf-8", errors="replace")
        end_time = time.perf_counter()
        decoding_time = end_time - start_time
        if progress: print(f"Decoding Finished in {decoding_time:.2f} seconds")
        return text
    
    def encode(self, text, progress=False, thread_id=None, finish=False):
        start_time = time.perf_counter()
        self.temp_ids = list(text.encode("utf-8"))
        merges_items = list(self.merges.items())

        for i, (pair, idx) in enumerate(merges_items):
            self.__merge(pair, idx)
            if progress:
                if thread_id:
                    print(f"Encoding {i*100/len(self.merges):.2f}% Completed - ID: {thread_id+1}")
                else:
                    print(f"Encoding {i*100/len(self.merges):.2f}% Completed")

        end_time = time.perf_counter()
        encoding_time = end_time - start_time
        if finish:
            if thread_id:
                print(f"Encoding Finished in {encoding_time:.2f} seconds - Thread ID: {thread_id+1}")
            else:
                print(f"Encoding Finished in {encoding_time:.2f} seconds")
        return self.temp_ids
    
    def __encode_multithreaded(self, text_chunks, tk_version, multithreading=False):

        if multithreading:
            with Pool() as pool:
                args = [(cpu_id, text_chunks, tk_version) for cpu_id in range(cpu_count())]
                results = pool.starmap(encode_chunk, args)
            temp_ids = [x for xs in results for x in xs]
        else:
            with open("realid_chunks+wiki16k", "rb") as f:
                temp_ids = pickle.load(f)

        return temp_ids
    
    def store(self, name="0"):
        name = str(name)
        store_path = os.path.join(self.path, "tokens")

        with open(os.path.join(store_path, "vocab" + name), "wb") as file:
            pickle.dump(self.vocab, file)

        with open(os.path.join(store_path, "merges" + name), "wb") as file:
            pickle.dump(self.merges, file)

    def load(self, name="0"):
        name = str(name)
        store_path = os.path.join(self.path, "tokens")

        with open(os.path.join(store_path, "vocab" + name), "rb") as file:
            self.vocab = pickle.load(file)

        with open(os.path.join(store_path, "merges" + name), "rb") as file:
            self.merges = pickle.load(file)
    
if __name__ == "__main__":
    print("Wrong File lil vro")