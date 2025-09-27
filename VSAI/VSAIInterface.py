print("Starting Program")

from VSALanguageModelTrain import *
from VSALanguageModelGenerate import *

def main():

    while True:

        if GPTConfig.nazli:
            key = "t"
        else:
            key = input("Train, Generate, Decode, Close (t, g, d, c): ")

        match key:
            case "t":
                Train = VSAITrain(GPTConfig())
                Train.train_model()

                if GPTConfig.nazli:
                    break

            case "g":
                Generate = VSAIGenerate(GPTConfig())

                if input("Conversation? (c): ") == "c":

                    n = 1
                    for username in Generate.usernames:
                        print(f"{n}. {username}")
                        n += 1
                    model_username = int(input("Select Model Username (1-14): ")) - 1
                    your_username = int(input("Select Your Username (1-14): ")) - 1

                    Generate.generate_conversation(model_username, your_username)
                else:
                    Generate.generate_model(input("Prompt: "))

            case "d":
                while True:
                    i = [int(s) for s in input(":").replace(",", "").split(" ")]
                    print(tk.decode(i))

            case "c":
                break
            
            case _:
                break

    print("Closing Program")

if __name__ == "__main__":
    main()