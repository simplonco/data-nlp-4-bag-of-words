---
title: "NLP 4 : Bag of Words"
description: "Découvre le sentiment analysis et transforme des textes en features numériques avec le Bag of Words (CountVectorizer) de scikit-learn."
show_toc: true
---

Continue ton voyage dans le monde du Natural Language Processing (NLP) en explorant le **sentiment analysis** !

## Objectifs

- Connaître le principe du _sentiment analysis_
- Comprendre la notion de _Bag of Words_
- Réaliser un _Bag of Words_ grâce à scikit-learn

## Pré-requis

Avoir validé la ressource suivante :

[Voir la ressource "NLP 3 - WordCloud"](https://simplonco.github.io/data-nlp-3-wordcloud/)

## Foule sentimentale

Rappel : convaincu·e que la démocratisation des lacets sans nœud contribuera à rendre le monde meilleur, tu as décidé de lancer ta propre marque. Afin de créer le produit idéal, tu as écumé les avis en ligne laissés par les gens ayant acheté des lacets sans nœuds chez les concurrents, dans la perspective de créer le modèle parfait. Puis tu as compris que faire ce travail à la main te prendrait un temps infini, et tu t'es tourné·e vers le text mining.

_Creativity time_ !

Pour créer une campagne marketing digne de ce nom pour ta marque, tu cherches à t'inspirer des plus percutants.

Tu tombes alors sur cette [publicité de Nike](https://www.youtube.com/watch?v=lomlpJREDzw). Après quelques investigations, quelle n'est pas ta surprise de découvrir que celle-ci offre un exemple passionnant de _sentiment analysis_, un sous-domaine du text mining.

En effet, il s'agit d'une campagne controversée, car elle a pour vedette Colin Kaepernick, un joueur de football américain connu pour [avoir posé un genou à terre durant l'hymne de son pays](https://fr.wikipedia.org/wiki/Protestations_durant_l%27hymne_am%C3%A9ricain_%28depuis_2016%29) en signe de protestation contre les violences policières frappant principalement les Noirs américains.

Or, l'annonce de la participation de Kaepernick à la publicité de Nike a d'abord connu un accueil négatif sur les réseaux sociaux. Mais une fois la vidéo diffusée, elle a graduellement fait basculer l'opinion publique en faveur de la marque.

Et c'est grâce au _sentiment analysis_ que ce renversement a pu être surveillé jour après jour, comme le montre cette [étude des tweets de l'époque](https://goelastic.com/analysis-the-kaepernick-impact-on-the-nike-brand/).

Intéressé·e ? Saute sur l'étape suivante pour apprendre à devenir, toi aussi, un·e analyste de tweets !

## Sentiment analysis : le principe

Le ***sentiment analysis***, dit aussi ***opinion mining***, est l'analyse des sentiments à partir de grandes quantités de données textuelles.

Pour en savoir plus, lis cet [article en français consacré à l'analyse sentiments](https://www.batvoice.com/blog/sentiment-analysis).

Le **sentiment analysis**, c'est l'utilisation d'un algorithme de classification (donc de Machine Learning supervisé), afin de classer automatiquement des textes en 2 catégories ou plus.  
Un usage très commun est le moteur anti-spam de votre boîte mail. L'algorithme s'entraine sur chaque nouveau mail quand on clique sur le bouton "ceci est un spam". Et sait reconnaitre les spams par la suite.

## Des tokens aux features

Tu as vu dans la ressource précédente que la tokenization d'un texte consistait à découper celui-ci en phrases ou en mots distincts. Or, les algorithmes de machine learning ne savent pas lire le langage humain : il va donc falloir convertir ces morceaux de texte en vecteurs de nombres qu'on appelle des **features**. Ce procédé de conversion s'appelle **feature extraction**.

Sans plus attendre, découvre deux techniques de feature extraction :

- **Bag of words** : comme pour les tokens, un bag of words compte le nombre d'occurrences d'un mot ou d'un groupe de mots.
- **TF-IDF** (term frequency–inverse document frequency) : ici, le but est de compter le nombre d'occurrences d'un mot dans une phrase, et de la comparer au nombre d'occurrences dans le corpus de texte en entier.

**Mais pourquoi fait-on cela ?**

Le but est d'obtenir de nombreuses colonnes numériques plutôt qu'une seule colonne de texte. En effet, les algorithmes de classification ne savent interpréter que les colonnes numériques.
{:.alert-info}

## Bag of words (CountVectorizer)

Prenons un dataset contenant des phrases :

| Index | Sentence |
| ----- | -------- |
| 0 | "It is good" |
| 1 | "It is not good" |
| 2 | "Do you like apples?" |
| 3 | "I like apples." |

Un "bag of words" consiste à créer autant de colonnes que de mots distincts (comme les tokens, mais en colonnes). Le but est donc d'obtenir ce résultat :

|  | apples | do | good | is | it | like | not | you |
| --- | ------ | --- | ---- | --- | --- | ---- | --- | --- |
| 0 | 0 | 0 | 1 | 1 | 1 | 0 | 0 | 0 |
| 1 | 0 | 0 | 1 | 1 | 1 | 0 | 1 | 0 |
| 2 | 1 | 1 | 0 | 0 | 0 | 1 | 0 | 1 |
| 3 | 1 | 0 | 0 | 0 | 0 | 1 | 0 | 0 |

Pour être plus précis, nous travaillerons parfois avec des mots, et leurs bigrammes (deux mots côte à côte). La colonne `good` et la colonne `not good` n'ont pas la même signification.

|  | apples | do | do you | good | is | is good | is not | it | it is | like | like apples | not | not good | you | you like |
| --- | ------ | --- | ------ | ---- | --- | ------- | ------ | --- | ----- | ---- | ----------- | --- | -------- | --- | -------- |
| 0 | 0 | 0 | 0 | 1 | 1 | 1 | 0 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 0 | 1 | 1 | 0 | 1 | 1 | 1 | 0 | 0 | 1 | 1 | 0 | 0 |
| 2 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 1 | 1 |
| 3 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 1 | 0 | 0 | 0 | 0 |

De la même manière, nous pouvons avoir des trigrammes, ou des n-grammes.

L'étape de nettoyage des stopwords permet de limiter les colonnes inutiles. De même, un lemmatizer ou un stemmer permet de mutualiser des colonnes, qui deviendront plus pertinentes.

Sur un grand nombre de textes, cela va générer énormément de colonnes. Un DataFrame pandas risque de prendre beaucoup de place en mémoire, et d'occasionner des lenteurs et des baisses de performance. Nous nous apercevons que plus le texte est grand, plus il a de `0` dans les cellules.  
Pour résoudre ce problème, nous utiliserons des **matrices creuses** (sparse matrix). Les matrices creuses allègent considérablement la mémoire nécessaire. En revanche, elles ne sont pas "visibles" sous forme de tableau. Un ordinateur sait s'y retrouver, mais pas nous. Nous devrons donc travailler sans la partie visuelle.

Grâce à cette matrice numérique, tu peux maintenant utiliser des algorithmes de machine learning

**La syntaxe**  
Nous retrouvons notre scikit-learn adoré ! Il inclut une fonction `CountVectorizer` qui permet de générer la matrice creuse.

```python
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

# Le dataset de phrases présenté plus haut
df = pd.DataFrame({'sentence': ["It is good", "It is not good", "Do you like apples?", "I like apples."]})

vectorizer = CountVectorizer()
vectorizer.fit(df['sentence'])
```

Vous pouvez alors afficher la liste des noms de colonnes avec la fonction `get_feature_names_out()` :

```python
print(vectorizer.get_feature_names_out())
# ['apples' 'do' 'good' 'is' 'it' 'like' 'not' 'you']
```

Tu peux ensuite transformer un corpus de texte grâce à cette liste :

```python
sparse_matrix = vectorizer.transform(df['sentence'])
```

L'étape du `fit` permet de générer la liste de mots. L'étape du `transform` permet de générer la matrice creuse. Tu peux faire un `fit` sur un texte, puis un `transform` sur un autre texte. Si aucun mot de la liste n'est présent dans le nouveau texte, tu obtiendras une matrice creuse avec uniquement des `0`.
{:.alert-info}

Si tu cherches à afficher la matrice creuse, tu obtiens son format, ici 4 lignes * 8 colonnes, soit 32 cellules, et seulement 13 éléments stockés.

```python
print(repr(sparse_matrix))
# <Compressed Sparse Row sparse matrix of dtype 'int64'
# 	with 13 stored elements and shape (4, 8)>
```

> Les algorithmes de classification inclus dans scikit-learn savent lire nativement les matrices creuses. Tu peux donc mettre une matrice creuse directement comme variable `X`.  
> Pour le reconvertir (c'est déconseillé si la matrice est grande) en matrice "dense", tu peux utiliser la fonction suivante : `sparse_matrix.toarray()`

L'étape de train-test split doit être réalisé avant l'entrainement du CountVectorizer pour s'assurer qu'il n'y ait pas d'overfitting. Les étapes sont donc les suivantes :
{:.alert-warning}

1. Train test split
2. Fit et transform du Vectorizer sur le train set
3. Fit et score du classifier sur le train set
4. Transform (sans fit !) du Vectorizer sur le test set
5. Predict et score du classifier sur le test set

**Paramètres du CountVectorizer**

A l'initialisation du CountVectorizer, tu peux spécifier quelques paramètres très intéressants. Citons notamment :

- **lowercase** : permet de convertir tout le texte en minuscule
- **stop\_words** : permet de spécifier une liste de stopwords, qui ne généreront donc pas de colonnes dédiées
- **ngram\_range** : permet de spécifier si des bigrammes ou n-grammes doivent être pris en compte
- **max\_features** : limite le nombre de mots maximum, en ne prenant que les mots les plus fréquents

Par exemple, nous pouvons prendre que les 2 mots les plus présents dans le dataset :

```python
vectorizer = CountVectorizer(max_features = 2)
vectorizer.fit(df['sentence'])
print(vectorizer.get_feature_names_out())
# ['apples' 'good']
```

## Ressources

**Documentation officielle du CountVectorizer**

[https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.CountVectorizer.html)
{:.alert-info}

## Challenge - Tweetons !

Entraîne-toi à classifier des tweets pour dire s'ils sont positifs ou négatifs. Ca pourrait être un outil très utile pour optimiser le travail d'un community manager.

1. Importe [cet ensemble de données](https://github.com/murpi/wilddata/raw/master/quests/tweets.zip) de tweets dans un DataFrame.
2. Ne garde que les tweets positifs et négatifs (tu excluras donc les `neutral`). Quel est le pourcentage de tweets positifs/négatifs ?
3. Copie la colonne `text` dans une **Série** `X`, et la colonne `sentiment` dans une **Série** `y`. Applique un train test split avec le `random_state = 32` et un `train_size` de 0.75.
4. Crée un modèle `vectorizer` avec scikit-learn en utilisant la méthode `Countvectorizer`.  Entraîne ton modèle sur `X_train`, puis crée une matrice de *features* `X_train_CV`. Crée la matrice `X_test_CV` sans ré-entraîner le modèle. Le format de la matrice `X_test_CV` doit être `4091x15806` avec `44633 stored elements`.
5. Entraîne maintenant une régression logistique avec les paramètres par défaut. Tu devrais obtenir les résultats suivants : `0.966` pour le jeu d'entraînement, et `0.877` pour le jeu de test.
6. Étape bonus : essaye d'afficher 10 tweets qui ont été mal prédits (faux positifs ou faux négatifs). Aurais-tu fait mieux que l'algorithme ?

### Critères de réussite

- *CountVectorizer* est utilisée pour le preprocessing
- La classification de tweets est faite grâce à un algorithme de régression logistique.
- La performance de l'algorithme de régression logistique est mesurée.
- Toutes les étapes sont réalisées.

---

[Voir la solution](solution){:.alert-info}
