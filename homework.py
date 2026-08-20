import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from collections import Counter
import matplotlib.pyplot as plt
import csv

nltk.download('punkt')
nltk.download('stopwords')

reviews = [
    "The product quality is excellent and delivery was fast.",
    "I am not satisfied with the service, very slow response.",
    "Great value for money, I will buy again.",
    "The packaging was damaged but the product works fine.",
    "Customer support was very helpful and polite.",
    "Terrible experience, I received the wrong item.",
    "Good quality but shipping took too long.",
    "Amazing product, highly recommend to everyone.",
    "The price is fair and the product is reliable.",
    "Not happy with the purchase, poor quality.",
    "Excellent service and fast delivery.",
    "The product broke after one week of use.",
    "Very satisfied, great quality and fast shipping.",
    "The website is easy to use and ordering was simple.",
    "Bad experience, customer support did not help."
]

df = pd.DataFrame({"review": reviews})
df.to_csv("feedback.csv", index=False)

df = pd.read_csv("feedback.csv")

df["clean_review"] = df["review"].str.lower().str.translate(str.maketrans('', '', string.punctuation))

num_rows = len(df)
avg_length = df["clean_review"].apply(lambda x: len(x.split())).mean()

print(f"Кількість рядків: {num_rows}")
print(f"Середня довжина відгуку (у словах): {avg_length:.2f}")

stop_words = set(stopwords.words("english"))

all_tokens = []
clean_tokens = []

for text in df["clean_review"]:
    tokens = word_tokenize(text)
    all_tokens.extend(tokens)
    filtered = [w for w in tokens if w not in stop_words and len(w) >= 3]
    clean_tokens.extend(filtered)

print(f"Загальна кількість токенів ДО очищення: {len(all_tokens)}")
print(f"Загальна кількість токенів ПІСЛЯ очищення: {len(clean_tokens)}")

counter = Counter(clean_tokens)
top_words = counter.most_common(15)

print("\nТоп-15 слів:")
for word, freq in top_words:
    print(f"{word}: {freq}")

words, freqs = zip(*top_words)
plt.figure(figsize=(10,6))
plt.barh(words, freqs, color="skyblue")
plt.xlabel("Frequency")
plt.ylabel("Word")
plt.title("Top 15 Frequent Words")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig("feedback_word_freq.png")
plt.show()

bigrams = list(nltk.bigrams(clean_tokens))
bigram_counter = Counter(bigrams)
top_bigrams = bigram_counter.most_common(10)

print("\nТоп-10 біграм:")
for bg, freq in top_bigrams:
    print(f"{' '.join(bg)}: {freq}")

with open("feedback_bigrams.csv", "w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(["Bigram", "Frequency"])
    for bg, freq in top_bigrams:
        writer.writerow([" ".join(bg), freq])
