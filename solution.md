---
title: "NLP 4 : Bag of Words - Solution"
description: "Découvre le sentiment analysis et transforme des textes en features numériques avec le Bag of Words (CountVectorizer) de scikit-learn."
show_toc: true
parent: "NLP 4 : Bag of Words"
---

Voici une solution au challenge. Ce n'est pas la seule possible, mais elle fonctionne !

## 1. Importer les tweets

`read_csv` sait lire directement un fichier CSV compressé, à partir de son URL.

```python
import pandas as pd

df = pd.read_csv("https://github.com/murpi/wilddata/raw/master/quests/tweets.zip")
print(df.shape)
# (27480, 4)
print(df.columns.tolist())
# ['textID', 'text', 'selected_text', 'sentiment']
```

## 2. Garder les tweets positifs et négatifs

```python
df = df[df['sentiment'] != 'neutral']
print(len(df))
# 16363
print(df['sentiment'].value_counts(normalize=True))
```

Sortie :

```text
sentiment
positive    0.524476
negative    0.475524
Name: proportion, dtype: float64
```

Il reste 16 363 tweets : 52,4 % de positifs et 47,6 % de négatifs. Les deux classes sont à peu près équilibrées.

## 3. Train test split

```python
from sklearn.model_selection import train_test_split

X = df['text']
y = df['sentiment']

X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=32, train_size=0.75)
print(X_train.shape, X_test.shape)
# (12272,) (4091,)
```

## 4. CountVectorizer

Le `fit` se fait uniquement sur `X_train`. Le jeu de test est seulement transformé, avec la liste de mots apprise sur le jeu d'entraînement.

```python
from sklearn.feature_extraction.text import CountVectorizer

vectorizer = CountVectorizer()
vectorizer.fit(X_train)

X_train_CV = vectorizer.transform(X_train)
X_test_CV = vectorizer.transform(X_test)

print(repr(X_test_CV))
# <Compressed Sparse Row sparse matrix of dtype 'int64'
# 	with 44633 stored elements and shape (4091, 15806)>
```

La matrice a bien 4091 lignes (les tweets du jeu de test), 15806 colonnes (les mots distincts du jeu d'entraînement) et 44633 éléments stockés.

## 5. Régression logistique

```python
from sklearn.linear_model import LogisticRegression

model = LogisticRegression()
model.fit(X_train_CV, y_train)

print(round(model.score(X_train_CV, y_train), 3))
# 0.966
print(round(model.score(X_test_CV, y_test), 3))
# 0.877
```

Le score est nettement meilleur sur le jeu d'entraînement que sur le jeu de test : le modèle fait de l'overfitting. Avec près de 88 % de bonnes prédictions sur des tweets qu'il n'a jamais vus, il reste très utile.

## 6. Bonus : les tweets mal prédits

On rassemble dans un DataFrame le texte, le vrai sentiment et la prédiction, puis on garde les lignes où les deux diffèrent.

```python
y_pred = model.predict(X_test_CV)

errors = pd.DataFrame({'text': X_test, 'sentiment': y_test, 'prediction': y_pred})
errors = errors[errors['sentiment'] != errors['prediction']]

print(len(errors))
# 502
print(errors['prediction'].value_counts().to_dict())
# {'negative': 266, 'positive': 236}
```

Le modèle se trompe sur 502 tweets : 266 tweets positifs prédits négatifs, et 236 tweets négatifs prédits positifs. Pour en lire 10 dans un notebook :

```python
pd.set_option('display.max_colwidth', None)
errors.head(10)
```

Parmi eux, on trouve par exemple le tweet positif « so glad i`m not at uni anymore », prédit négatif. Le Bag of Words compte les mots un par un : il voit `not`, mais ne sait pas à quoi il se rapporte. C'est une limite que les bigrammes (`ngram_range`) peuvent en partie corriger.
{:.alert-info}
