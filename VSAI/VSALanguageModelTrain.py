import os
import random
if __name__ == "__main__":
    path_train = "C:/Users/ardad/Desktop/VSAI/wikipedia_texts/texts_encoded"
    path_val = "C:/Users/ardad/Desktop/VSAI/wikipedia_texts/texts_val_encoded"

    
    for i in range(134):
        train_titles = os.listdir(path_train)
        title = train_titles[random.randrange(0, len(train_titles))]
        print(title)
        os.rename(os.path.join(path_train, title), os.path.join(path_val, title))
    print("finished")

from VSAIModel import *
import msvcrt
import random

class VSAITrain:

    def __init__(self, config):
        self.config = config

        # Creating the Model
        self.model = VSAIModel(self.config)
        #model = torch.compile(model) # should increase performance doesn't work on windows i should switch to linux
        torch.set_float32_matmul_precision("high") # should increase performance doesn't work on my gpu
        self.model.to(self.config.device)
        print(sum(p.numel() for p in self.model.parameters()), 'parameters')

        # Creating the Optimizer and Learning Rate Scheduler
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.max_lr, betas=(0.9, 0.98), weight_decay=self.config.weight_decay)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(self.optimizer, lr_lambda= lambda step: lr_scheduler_graph.lr_change(step, self.config.warmup_steps, self.config.total_steps, self.config.reset_steps, self.config.min_lr / self.config.max_lr))

        # Creating Data Loader
        if self.config.train_one_text:
            self.loader = DataLoaderSingle(self.config.batch_size, self.config.time_size, self.config.train_text_encoded)
        else:
            self.loader = DataLoaderMultiple(self.config.batch_size, self.config.time_size, self.config.train_folder_encoded, self.config.val_folder_encoded)
        

    # Model Loading
    def load_model(self, checkpoint, model, optimizer):
        epoch = checkpoint["epoch"]
        steps = checkpoint["steps"]
        return_model = model.load_state_dict(checkpoint["model_state"])
        return_optimizer = optimizer.load_state_dict(checkpoint["optim_state"])

        return epoch, steps, return_model, return_optimizer
    
    def train_model(self):
        os.makedirs("logs", exist_ok=True)
        with open("logs/log.log", "w") as f:
            pass

        # Training Loop
        step = 0
        losses = [0] * 10
        continue_training = True
        approx = True
        val_loss_accum = 0.0
        val_loss_steps = self.loader.val_steps
        start_time = time.perf_counter()

        while True:

            step += 1

            if (step - 1) % self.config.log_val_period == 0:
                start_time_val = time.perf_counter()
                self.model.eval()
                with torch.no_grad():
                    val_loss_accum = 0.0
                    for i in range(val_loss_steps):
                        x, y = self.loader.next_batch_val(step=i)
                        x, y = x.to(self.config.device), y.to(self.config.device)
                        logits, loss = self.model(x, y)
                        loss = loss / val_loss_steps
                        val_loss_accum += loss.detach()
                    stop_time_val = time.perf_counter() - start_time_val
                    log = f"Validation Loss: {val_loss_accum.item():.6f}, Time Took: {stop_time_val:.4f}"
                    with open("logs/log.log", "a") as f:
                        f.write(log + "\n")
                self.model.train()
            if not continue_training: break

            self.optimizer.zero_grad(set_to_none=True)
            loss_accum = 0.0
            for _ in range(self.config.accum_steps):
                xb, yb = self.loader.next_batch_train()
                xb, yb = xb.to(self.config.device), yb.to(self.config.device)
                with torch.autocast(device_type=self.config.device, dtype=torch.bfloat16): # should increase performance doesn't work on my gpu
                    logits, loss = self.model(xb, yb)
                loss = loss / self.config.accum_steps
                loss_accum += loss.detach()
                loss.backward()

            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            self.optimizer.step()
            torch.cuda.synchronize()
            self.scheduler.step()
            
            losses[step % 10] = loss_accum
            if step % self.config.log_period == 0 or step == 1:
                avg_loss = sum(losses) / len(losses)
                stop_time = time.perf_counter() - start_time
                log = f"Time took: {stop_time:.4f}, Epoch: {self.loader.epoch:2}, Step: {step:4}, Loss: {loss_accum:.4f}, Average Loss: {avg_loss:.4f}, Learning_Rate: {self.scheduler.get_last_lr()[0]}"
                with open("logs/log.log", "a") as f:
                    f.write(log + "\n")
                start_time = time.perf_counter()

            if approx and step == self.config.log_period * 2:
                print(f"Approximate Time Left: {(stop_time_val * (self.config.total_steps // self.config.log_val_period) + stop_time * (self.config.total_steps // self.config.log_period)) / 60:.4f} Minutes")
                approx = False

            if msvcrt.kbhit():
                key = msvcrt.getch()
                if key == b's':
                    continue_training = False
                elif key == b'g':
                    lr_scheduler_graph.main()

            if step > self.config.total_steps:
                continue_training = False
        
        log = f"Training Loss: {loss_accum.item():.6f}, Validation Loss: {val_loss_accum:.6f}"
        with open("logs/log.log", "a") as f:
            f.write("\n" + log + "\n")
        print(log)

        if self.config.nazli:
            save = "s"
        else:
            save = input("Save? (s): ")

        if save == "s":
            checkpoint = {
                "epoch": self.loader.epoch,
                "steps": step,
                "model_state": self.model.state_dict(),
                "optim_state": self.optimizer.state_dict()
                }
            torch.save(checkpoint, "checkpoint.pth")

        if self.config.nazli:
            generate = "g"
        else:
            generate = input("Generate? (g): ")
        
        if generate == "g":
            print("Generating...")
            xb = xb[0].unsqueeze(0)
            generated = tk.decode(self.model.generate(xb, n_new_tokens=self.config.n_new_tokens)[0].tolist())
            print(tk.decode(xb.tolist()[0]))
            print("*****\n\n*****")
            print(generated[len(tk.decode(xb.tolist()[0])):])

        print("Finsihed Training")

# Data Loading
class DataLoaderMultiple:

    def __init__(self, B, T, train_folder_encoded, val_folder_encoded):
        self.train_folder_path = train_folder_encoded
        self.val_folder_path = val_folder_encoded
        self.text_files_train = os.listdir(train_folder_encoded) # "wikipedia_texts/texts_encoded"
        self.text_files_val = os.listdir(val_folder_encoded) # "wikipedia_texts/texts_val_encoded"
        self.stitch_count = 10
        self.used_train = [False] * len(self.text_files_train)
        self.batches = B
        self.sequence = T
        self.epoch = 0
        self.current_position = 0

        self.train_tokens = []
        self.val_tokens = []

        self.load_tokens(True)
        self.load_tokens(False)

        self.val_steps = len(self.val_tokens) // (self.batches * self.sequence)

    def next_batch_train(self):
        buff = self.train_tokens[self.current_position : self.current_position + (self.batches * self.sequence) + 1]
        x = (buff[:-1]).view(self.batches, self.sequence)
        y = (buff[1:]).view(self.batches, self.sequence)
        self.current_position += self.batches * self.sequence

        if self.current_position + (self.batches * self.sequence) + 1 > len(self.train_tokens):
            self.load_tokens(False)

        return x, y
    
    def next_batch_val(self, step):
        pos = step * self.batches * self.sequence
        buff = self.val_tokens[pos : pos + (self.batches * self.sequence) + 1]
        x = (buff[:-1]).view(self.batches, self.sequence)
        y = (buff[1:]).view(self.batches, self.sequence)

        return x, y

    def load_tokens(self, is_val):
        if is_val:
            buffer = []
            for file in self.text_files_val:
                path = os.path.join(self.val_folder_path, file)

                with open(path, "rb") as f:
                    text_encoded = pickle.load(f)

                text_encoded.append(20478)

                buffer.append(text_encoded)

            buffer = [x for xs in buffer for x in xs]

            self.val_tokens = torch.tensor(buffer)
        else:
            self.current_position = 0

            if self.used_train.count(False) < self.stitch_count:
                self.epoch += 1
                self.used_train = [False] * len(self.text_files_train)

            buffer = []
            false_indices = [i for i, val in enumerate(self.used_train) if not val]
            for i in range(self.stitch_count):
                idx = random.choice(false_indices)
                self.used_train[idx] = True

                path = os.path.join(self.train_folder_path, self.text_files_train[idx])

                with open(path, "rb") as f:
                    text_encoded = pickle.load(f)

                text_encoded.append(20478)

                buffer.append(text_encoded)

            buffer = [x for xs in buffer for x in xs]

            self.train_tokens = torch.tensor(buffer)

class DataLoaderSingle:

    def __init__(self, B, T, train_text_encoded):
        self.batches = B
        self.sequence = T

        with open(train_text_encoded, "rb") as file:
            self.tokens = torch.tensor(pickle.load(file))

        n = int(0.9 * len(self.tokens))
        self.train_tokens = self.tokens[:n]
        self.val_tokens = self.tokens[n:]
        self.val_steps = len(self.val_tokens) // (self.batches * self.sequence)

        print(f"Loaded {len(self.tokens)} Tokens, Train: {len(self.train_tokens)} Val: {len(self.val_tokens)}")
        print(f"Epoch: {len(self.train_tokens) // (B * T) - 1} Steps, Shift Restart: {self.batches * self.sequence} Epochs")

        self.shift = 0
        self.current_position = 0
        self.epoch = 1

    def next_batch_train(self):
        buff = self.train_tokens[self.current_position : self.current_position + (self.batches * self.sequence) + 1]
        x = (buff[:-1]).view(self.batches, self.sequence)
        y = (buff[1:]).view(self.batches, self.sequence)
        self.current_position += self.batches * self.sequence

        if self.current_position + (self.batches * self.sequence) + 1 > len(self.train_tokens):
            self.shift += 1
            if self.shift >= self.batches * self.sequence:
                self.shift = 0
            self.current_position = self.shift
            self.epoch += 1

        return x, y
    
    def next_batch_val(self, step):
        pos = step * self.batches * self.sequence
        buff = self.val_tokens[pos : pos + (self.batches * self.sequence) + 1]
        x = (buff[:-1]).view(self.batches, self.sequence)
        y = (buff[1:]).view(self.batches, self.sequence)

        return x, y

class DataLoaderMultipleOld:
    def __init__(self, B, T, train_folder_encoded, val_folder_encoded):
        self.train_folder_path = train_folder_encoded
        self.val_folder_path = val_folder_encoded
        self.text_files_train = os.listdir(train_folder_encoded) # "wikipedia_texts/texts_encoded"
        self.text_files_val = os.listdir(val_folder_encoded) # "wikipedia_texts/texts_val_encoded"
        self.batches = B
        self.sequence = T
        self.epoch = 1
        self.current_file_train = -1
        self.current_file_val = -1
        self.current_position_train = 0
        self.step_position_val = 0
        self.train_tokens = []
        self.val_tokens = []
        self.load_next_text(True)
        self.load_next_text(False)

        total_val_tokens = 0
        for text in self.text_files_val:
            path = os.path.join(val_folder_encoded, text)
            with open(path, "rb") as file:
                a = pickle.load(file)
            total_val_tokens += len(a)
        self.val_steps = total_val_tokens // (self.batches * self.sequence)

        print(f"Text Files Count Train: {len(self.text_files_train)}, Val: {len(self.text_files_val)}, Val Steps: {self.val_steps}")

    def next_batch_train(self):
        buff = self.train_tokens[self.current_position_train : self.current_position_train + (self.batches * self.sequence) + 1]
        x = (buff[:-1]).view(self.batches, self.sequence)
        y = (buff[1:]).view(self.batches, self.sequence)
        self.current_position_train += self.batches * self.sequence

        if self.current_position_train + (self.batches * self.sequence) + 1 >= len(self.train_tokens):
            self.load_next_text(False)
            self.current_position_train = 0
        
        return x, y
    
    def next_batch_val(self, step):
        if step == 0:
            self.step_position_val = 0
        if ((step + 1) * (self.batches * self.sequence)) + 1 >= len(self.val_tokens):
            self.load_next_text(True)
            self.step_position_val = step
        step = step - self.step_position_val
        pos = step * self.batches * self.sequence
        buff = self.val_tokens[pos : pos + (self.batches * self.sequence) + 1]
        x = (buff[:-1]).view(self.batches, self.sequence)
        y = (buff[1:]).view(self.batches, self.sequence)

        return x, y

    def load_next_text(self, is_val):
        if is_val:
            while True:
                self.current_file_val += 1
                if self.current_file_val == len(self.text_files_val):
                    self.current_file_val = 0
                path = os.path.join(self.val_folder_path, self.text_files_val[self.current_file_val])

                with open(path, "rb") as file:
                    text_ids = pickle.load(file)

                if len(text_ids) > (self.batches * self.sequence) + 1:
                    break
            
            self.val_tokens = torch.tensor(text_ids)
        else:
            while True:
                self.current_file_train += 1
                if self.current_file_train == len(self.text_files_train):
                    self.current_file_train = 0
                    self.epoch += 1
                text_file = self.text_files_train[self.current_file_train]
                path = os.path.join(self.train_folder_path, text_file)

                with open(path, "rb") as file:
                    text_ids = pickle.load(file)

                if len(text_ids) > (self.batches * self.sequence) + 1:
                    break
            print(text_file)
            self.train_tokens = torch.tensor(text_ids)
            