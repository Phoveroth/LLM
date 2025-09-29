if __name__ == "__main__":
    print("Wrong File")
    exit()

from VSAIModel import *

class VSAIGenerate:

    def __init__(self, config):
        self.config = config

        self.model = VSAIModel(self.config)
        self.model.to(self.config.device)
        print(sum(p.numel() for p in self.model.parameters()), 'parameters')

        self.checkpoint = torch.load("VSAI/checkpoint.pth", map_location=self.config.device)

        self.epoch = self.checkpoint["epoch"]
        self.steps = self.checkpoint["steps"]
        self.model.load_state_dict(self.checkpoint["model_state"])

        print(f"Epoch: {self.epoch}, Steps: {self.steps}")

        self.usernames = ["eri", "pongo", "kutsanmisbebek", "citrusentropy",
                        "pelichu", "dainty", "dustytrash", "knight", "ardadsaw",
                        "atilyano", "snoppysmith", "uglycheeseballs", "fastcarsbadkids",
                        "bamboozled"]

    def generate_model(self, prompt=None):
        if prompt == None:
            context = torch.zeros((1, 1), dtype=torch.long, device=self.config.device)
        else:
            context = tk.encode(prompt)
            context = torch.tensor(context, dtype=torch.long, device=self.config.device).unsqueeze(0)
        
        print(tk.decode(self.model.generate(context, n_new_tokens=self.config.n_new_tokens)[0].tolist()))

    def generate_conversation(self, model_username, your_username, show=False):
        conversation_idx = []
        while True:
            input_message = input(f" {self.usernames[your_username]}: ")
            if input_message  == "TERMINATE":
                break
            input_line = " " + self.usernames[your_username] + ": " + input_message
            conversation_idx += tk.encode(input_line)
            crop = len(conversation_idx)

            output_line = "\n " + self.usernames[model_username] + ":"
            conversation_idx += tk.encode(output_line)
            if show: print(f"------------{conversation_idx}")
            conversation_idx = self.model.generate_conversation(torch.tensor(conversation_idx, dtype=torch.long, device=self.config.device).unsqueeze(0), self.config.n_max_convo)[0].tolist()
            print(tk.decode(conversation_idx[crop+1:-1]))
    