import pandas as pd
import string
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from gensim.models import Word2Vec
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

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

stop_words = set(stopwords.words("english"))
tokenized_sentences = []

for text in reviews:
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    tokens = word_tokenize(text)
    filtered = [w for w in tokens if w not in stop_words and len(w) >= 3]
    tokenized_sentences.append(filtered)

print("Приклад токенізованого речення:", tokenized_sentences[0])

model = Word2Vec(sentences=tokenized_sentences,
                 vector_size=100, window=5, min_count=2, sg=1)

key_words = ["good", "service", "price", "delivery"]

print("\nСемантична близькість:")
for word in key_words:
    if word in model.wv:
        similar = model.wv.most_similar(word, topn=5)
        print(f"{word}: {similar}")
    else:
        print(f"{word}: слово відсутнє у словнику")

words = list(model.wv.index_to_key)
vectors = [model.wv[w] for w in words]

kmeans = KMeans(n_clusters=5, random_state=42)
labels = kmeans.fit_predict(vectors)

clusters = {}
for word, label in zip(words, labels):
    clusters.setdefault(label, []).append(word)

print("\nКластери слів:")
for cluster_id, cluster_words in clusters.items():
    print(f"Cluster {cluster_id}: {cluster_words[:10]}")

pca = PCA(n_components=2)
reduced = pca.fit_transform(vectors) * 100
plt.figure(figsize=(10, 8))
for i, word in enumerate(words):
    plt.scatter(reduced[i, 0], reduced[i, 1], c=f"C{labels[i]}", s=50)
    plt.text(reduced[i, 0]+0.01, reduced[i, 1]+0.01, word, fontsize=8)

plt.title("Semantic Clusters of Words")
plt.savefig("semantic_clusters.png")
plt.show()
