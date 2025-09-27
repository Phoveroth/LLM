import wikipediaapi
import os
import sys
sys.path.append('tokenization')
import tokenizer
import re

tk = tokenizer.Tokenizer()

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

        for filename in os.listdir(os.path.join(path, "real_texts")):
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

                print(f"{filename} is done")

    def combine(self):
        path = os.path.join(os.getcwd(), "wikipedia_texts")
        text = ""

        for filename in os.listdir(os.path.join(path, "texts")):
            with open(os.path.join(path, "texts", filename), "r", encoding="utf-8") as f:
                text += f.read()

            with open(os.path.join(path, "combined.txt"), "w", encoding="utf-8") as f:
                f.write(text)

    def tokenize(self, vocab_size, save_name):
        with open("wikipedia_texts/combined.txt", "r", encoding="utf-8") as file:
            text = file.read()

        tk.train(text, vocab_size, True)
        tk.store(save_name)

    def sanitize_filename(self, name):
        return re.sub(r'[\\/*?:"<>|]', "_", name)

    def test(self, title):
        page = self.wiki_en.page(title)

        print(page.text)

print("Starting Program")

wiki_extractor = WikiExtractor()

with open("wikipedia_texts/titles.txt", "r", encoding="utf-8") as file:
    titles_text = file.read()

Titles_en = titles_text.split("\n")

i = 0
for title in Titles_en:
    wiki_extractor.extract(title, "en")
    print(f"{(i*100)/(len(Titles_en)):.2f}%")
    i += 1

wiki_extractor.delete_spaces()

""" Titles_en = [
    "Artificial intelligence", "Machine learning", "Neural network", "Deep learning", 
    "Natural language processing", "Reinforcement learning", "Quantum computing", 
    "Computer vision", "Robotics", "Data science", "Algorithm", "Big data", 
    "Convolutional neural network", "Support vector machine", "Artificial neural network", 
    "Supervised learning", "Unsupervised learning", "Genetic algorithm", "K-means clustering", 
    "TensorFlow", "PyTorch", "Python (programming language)", "JavaScript", "C++ (programming language)", 
    "Algorithmic bias", "Data mining", "Cloud computing", "Cybersecurity", "Blockchain", 
    "Internet of Things", "Autonomous vehicle", "Human-computer interaction", "Chatbot", "Speech recognition", 
    "Machine vision", "Turing machine", "AI ethics", "Artificial general intelligence", 
    "Computational neuroscience", "AI safety", "Reinforcement learning in robotics", "Deep reinforcement learning", 
    "AI in healthcare", "AI in finance", "Swarm intelligence", "Neural architecture search", "Cognitive computing", 
    "Genetic programming", "Data privacy", "Bioinformatics", "Ethics", "Morality", "Logic", "Critical thinking", 
    "Rationality", "Free will", "Utilitarianism", "Deontology", "Virtue ethics", "Existentialism", "Phenomenology", 
    "Empiricism", "Rationalism", "Ontology", "Epistemology", "Mind-body problem", "Dualism", "Monism", 
    "Idealism", "Pragmatism", "Stoicism", "Stoic philosophy", "Platonism", "Aristotelianism", "Postmodernism", 
    "Nihilism", "Skepticism", "Hermeneutics", "Dialectics", "Social contract", "Moral relativism", 
    "Ethical egoism", "Cultural relativism", "Consequentialism", "Virtue theory", "Trolley problem", 
    "Philosophy of mind", "Philosophy of language", "Epistemic justification", "Moral philosophy", 
    "Political philosophy", "Aesthetics", "Metaphysics", "Logic of time", "Modal logic", "Mathematical logic", 
    "Logical positivism", "Formal logic", "Predicate logic", "Propositional logic", "Deontic logic", 
    "Inductive reasoning", "Deductive reasoning", "Logical fallacies", "Confirmation bias", "Cognitive bias", 
    "Heuristics", "Game theory", "Decision theory", "Prisoner's dilemma", "Rational choice theory", 
    "Risk and uncertainty", "Social psychology", "Cognitive psychology", "Behavioral psychology", "Human behavior", 
    "Psychoanalysis", "Psychiatry", "Cognitive dissonance", "Self-deception", "Mindfulness", "Emotional intelligence", 
    "Personality psychology", "Intelligence", "Self-concept", "Self-esteem", "Mood disorders", "Anxiety", "Depression", 
    "Stress", "Addiction", "Neuroscience", "Neuroplasticity", "Neuroeconomics", "Neurofeedback", "Mental health", 
    "Mental illness", "Psychotherapy", "Psychological testing", "Personality disorders", "Cognitive-behavioral therapy", 
    "Social learning theory", "Attachment theory", "Motivation", "Flow state", "Empathy", "Group dynamics", 
    "Interpersonal communication", "Conflict resolution", "Leadership", "Social influence", "Obedience", "Conformity", 
    "Power dynamics", "Identity", "Self-identity", "Gender identity", "Sexual orientation", "Cultural psychology", 
    "Cross-cultural psychology", "Psychometrics", "Quantitative psychology", "Research methods in psychology", 
    "Experimental psychology", "Quantitative research", "Qualitative research", "Research ethics", "Informed consent", 
    "Research bias", "Ethics in psychology", "Psychological testing", "Personality traits", "Big Five personality traits", 
    "Emotional regulation", "Perception", "Sensation", "Attention", "Memory", "Learning", "Language acquisition", 
    "Neuroethics", "Computational psychology", "Human cognition", "Cognitive neuroscience", "Evolutionary psychology", 
    "Psychological resilience", "Social perception", "Moral psychology", "Personality development", "Mental disorders", 
    "Sleep psychology", "Aging and cognition", "Family psychology", "Child development", "Nonverbal communication", 
    "Aggression psychology", "Stress management", "Personality assessment", "Psychological well-being", "History of the world", 
    "World War I", "World War II", "Ancient Greece", "Ancient Rome", "Medieval history", "Renaissance", 
    "Industrial Revolution", "Cold War", "Modern history", "Colonialism", "Imperialism", "French Revolution", 
    "American Revolution", "Chinese history", "Japanese history", "African history", "European history", "History of Islam", 
    "History of Christianity", "History of Judaism", "Philosophy of history", "Cultural anthropology", "Sociology", 
    "Social structures", "Politics", "Democracy", "Republic", "Monarchy", "Communism", "Fascism", "Feudalism", 
    "Nationalism", "Globalization", "Human rights", "United Nations", "Humanitarianism", "Slavery", "Civil rights movement", 
    "Labor movement", "Women’s rights movement", "LGBTQ+ rights", "War on Terror", "National security", "Peace studies", 
    "Environmental history", "History of science", "Scientific revolution", "Historical revisionism", "Philosophy of religion", 
    "Theism", "Atheism", "Agnosticism", "Buddhism", "Hinduism", "Christianity", "Islam", "Judaism", "Sikhism", "Confucianism", 
    "Taoism", "Zoroastrianism", "Mythology", "Creation myths", "Ancient religions", "Religious tolerance", "Religious fundamentalism", 
    "The Enlightenment", "Secularism", "Religious pluralism", "Meditation", "Faith-based movements", "Theism vs atheism", 
    "Religious ethics", "Secular ethics", "Ethics of war", "Global religions", "Interfaith dialogue", "Religion and science", 
    "Political history", "Ancient civilizations", "The Silk Road", "Age of Exploration", "Crusades", "The Spanish Inquisition", 
    "Ancient Egypt", "Mesopotamia", "The Americas before European arrival", "African kingdoms", "Aztec Empire", 
    "Maya civilization", "Inca Empire", "Colonial India", "Mongol Empire", "Ottoman Empire", "Byzantine Empire", 
    "Ancient China", "The Great Wall of China", "Ancient Japan", "The Roman Empire",
    "minecraft", "genshin impact", "discord", "common sense", "homestuck", "twitter",
    "instagram", "hoyoverse"
]

Titles_tr = [
    "yapay zeka", "makine öğrenmesi", "derin öğrenme", "doğal dil işleme", "sinir ağları", 
    "robotik", "neural network", "bilgisayar bilimi", "felsefe", "etik", 
    "psikoloji", "ahlak", "matematik", "fizik", "kimya", 
    "biyoloji", "tarih", "insan hakları", "demokrasi", "toplum", 
    "eğitim", "okul", "kitap", "sanat", "edebiyat", 
    "felsefi akımlar", "aydınlanma", "antropoloji", "din", "dünya tarihi", 
    "Türk tarihi", "Osmanlı İmparatorluğu", "İslam", "Hristiyanlık", "Judaism", 
    "eğitim sistemi", "teknoloji", "sosyal medya", "uzay", "astronomi", 
    "coğrafya", "iklim değişikliği", "çevre", "sürdürülebilirlik", "yönetim", 
    "ekonomi", "ticaret", "sanayi devrimi", "yenilenebilir enerji", "sağlık", 
    "pandemi", "gıda güvenliği", "yapılacaklar listesi", "yazılım mühendisliği", "blokzinciri",
    "izmit", "istanbul", "türkiye"
]

Titles_eval_en = [
    "Information theory", "Bayesian statistics", "Edge computing", "Augmented reality",
    "Internet governance", "Digital signal processing", "Computer graphics", "Human–computer interaction",
    "Virtual reality", "Cyber-physical systems", "Computational linguistics", "Semantic web",
    "Cognitive science", "Philosophy of science", "Philosophy of technology", "Philosophy of mathematics",
    "Philosophy of logic", "Philosophy of mind"
]

Titles_eval_tr = [
    "yapay sinir ağı", "evrim teorisi",
    "bilinç", "ahlak felsefesi", "düşünce deneyi",
    "makine etiği", "özgür irade",
    "sinirbilim", "bilişsel psikoloji", "analitik felsefe"
]

i = 0
for title in Titles_eval_en:
    wiki_extractor.extract(title, "en")
    print(f"{(i*100)/(len(Titles_en)+len(Titles_tr)):.2f}%")
    i += 1

for title in Titles_eval_tr:
    wiki_extractor.extract(title, "tr")
    print(f"{(i*100)/(len(Titles_en)+len(Titles_tr)):.2f}%")
    i += 1

wiki_extractor.delete_spaces()

print(len(Titles_tr))
print(len(Titles_en)) """

print("Finished")