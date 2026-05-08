# Tennis Betting AI

Projet perso que j'ai monté pour automatiser l'analyse de paris tennis.
L'idée c'est pas de prédire match par match (tout le monde fait ça et c'est nul), mais d'entraîner un réseau à gérer une bankroll sur plusieurs matchs d'affilée — comme un vrai parieur qui réfléchit sur une session entière.

Le bot Telegram m'envoie les opportunités détectées, je décide si je mise ou pas. Aucun pari automatique.

## Comment ça marche

Le réseau est entraîné avec un algorithme génétique sur 10 ans de données historiques ATP/WTA avec les vraies cotes bookmaker. À chaque génération, les réseaux qui ont fait le meilleur ROI simulé survivent et se reproduisent. Les autres sont éliminés.

Pour chaque match, le réseau reçoit :
- Les stats des deux joueurs (classement, Elo maison, forme sur 5/10/20 matchs, H2H, perfs par surface)
- L'état de la session en cours (bankroll actuelle, wins/losses, streak)

Il répond avec : quel type de pari, à quelle hauteur (% bankroll), et un score de confiance. Si la confiance dépasse le seuil configuré, je reçois une notification Telegram.

## Setup

```bash
git clone https://github.com/ton-pseudo/AI_Prono_Tennis
cd AI_Prono_Tennis

pip install -r requirements.txt

cp config.example.yaml config.yaml
# éditer config.yaml : mettre ton token Telegram et ton chat_id
```

## Utilisation

```bash
# 1. Télécharger les données (une seule fois)
python main.py collect

# 2. Calculer les features
python main.py features

# 3. Lancer l'entraînement (quelques heures sur CPU)
python main.py train

# 4. Démarrer le bot
python main.py bot
```

Pour reprendre un entraînement interrompu :
```bash
python main.py train --resume
```

Test rapide pour vérifier que le pipeline tourne :
```bash
python main.py test
```

## Configuration

Tout est dans `config.yaml` (copié depuis `config.example.yaml`).

Les paramètres qui changent vraiment les résultats :

```yaml
evolution:
  population_size: 100    # plus grand = meilleur, mais + lent
  generations: 200        # idem
  session_length: 10      # nombre de matchs par session simulée

telegram:
  min_confidence: 0.65    # monter à 0.70 si trop de faux positifs
```

## Données

Les données viennent de [tennis-data.co.uk](http://www.tennis-data.co.uk) — gratuites, ATP et WTA, avec les cotes Bet365 et Pinnacle. Le script télécharge automatiquement de 2014 à aujourd'hui.

## Structure

```
data/
  collector.py    téléchargement et nettoyage
  features.py     feature engineering (48 variables par match)
evolution/
  genome.py       réseau neuronal + opérations génétiques
  fitness.py      simulation bankroll
  trainer.py      boucle d'entraînement
bot/
  telegram_bot.py notifications + boutons de suivi
main.py           point d'entrée
```

## Avertissement

Ça reste des paris sportifs. Le système améliore les décisions mais ne garantit rien. Jouer avec des mises raisonnables.
