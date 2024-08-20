# ai-search-demo

## Installation
Pour installer le projet, il suffit de cloner le repo git: 
```
git clone git@github.com:actualtysoft/ai-search-demo.git
```
Ensuite, dans un environnement virtuel, installer **poetry** :
```
pip install poetry
```
Et enfin, installer les dépendances du **poetry.lock** :
```
poetry install
```

## Cohere API key
Créer un fichier **`.env`** et y ajouter la ligne :
```
COHERE_API_KEY=<your_API_key>
```
Il est possible d’avoir une clé API de test sur le site de [Cohere](https://dashboard.cohere.com/welcome/register).
Une fois son compte créé, il suffit de se rendre sur l’onglet [API Keys](https://dashboard.cohere.com/api-keys) pour avoir sa propre clé d’API de test.

## Gradio app
Pour lancer l’app Gradio, il suffit de lancer la commande suivante:
```
python app.py
``` 
