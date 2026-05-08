"""
Point d'entrée principal.

Usage :
  python main.py collect          → télécharge les données historiques
  python main.py features         → calcule les features
  python main.py train            → lance l'entraînement génétique
  python main.py train --resume   → reprend depuis le dernier checkpoint
  python main.py dashboard        → ouvre le dashboard temps réel (optionnel)
  python main.py backtest         → rejoue le meilleur modèle sur données de test
  python main.py backtest --gen 140  → idem avec le checkpoint génération 140
  python main.py backtest --quiet    → sans affichage match par match
  python main.py backtest --flat-stake 10  → mise fixe de 10 unités (ROI honnête)
  python main.py bot              → démarre le bot Telegram
  python main.py test             → test rapide sur 5 générations
"""

import sys
import yaml


def load_config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


def cmd_collect():
    from data.collector import collect_all
    print("=== Collecte des données historiques ===")
    df = collect_all()
    print(f"\n✓ {len(df)} matchs collectés")


def cmd_features():
    from data.collector import load_processed
    from data.features import build_feature_matrix, save_features
    print("=== Calcul des features ===")
    raw = load_processed()
    print(f"  {len(raw)} matchs bruts chargés")
    feat_df = build_feature_matrix(raw)
    save_features(feat_df)
    print(f"✓ {len(feat_df)} matchs avec features")


def cmd_train(resume: bool = False):
    from evolution.trainer import train
    config = load_config()
    resume_path = "models/final_population.pkl" if resume else None
    print("=== Entraînement génétique ===")
    best = train(resume_from=resume_path, config=config)
    print(f"\n✓ Meilleur genome : fitness={best.fitness:.4f}")


def cmd_dashboard(port: int = 8765):
    from server.dashboard import run
    run(port=port)


def cmd_backtest(gen: int | None = None, verbose: bool = True, flat_stake: float | None = None):
    from evolution.backtest import run_backtest
    run_backtest(gen=gen, verbose=verbose, flat_stake=flat_stake)


def cmd_bot():
    from bot.telegram_bot import TennisBettingBot
    print("=== Démarrage du bot Telegram ===")
    bot = TennisBettingBot()
    bot.run()


def cmd_test():
    """Test rapide : 5 générations, population de 10."""
    from data.features import load_features
    from evolution.genome import make_population
    from evolution.fitness import evaluate_population
    from evolution.trainer import next_generation

    config = load_config()
    config["evolution"]["population_size"] = 10
    config["evolution"]["generations"] = 5
    config["evolution"]["elite_keep"] = 2

    print("=== Test rapide (5 générations, pop=10) ===")
    feature_df = load_features(config)
    population = make_population(10, config)

    for gen in range(5):
        population, logs = evaluate_population(population, feature_df, config, n_sessions=5)
        best = population[0]
        log = logs[0]  # aligné sur le meilleur après tri
        print(
            f"  Gen {gen+1} | best={best.fitness:+.4f} | "
            f"roi={log.get('mean_roi', 0):+.3f} | "
            f"sharpe={log.get('mean_sharpe', 0):+.4f} | "
            f"skip={log.get('mean_skip_rate', 0):.2f} | "
            f"bets/s={log.get('mean_bets_per_session', 0):.1f} | "
            f"dd={log.get('mean_drawdown', 0):.3f}"
        )
        population = next_generation(population, config)

    print("\nTest termine - le pipeline fonctionne.")


def main():
    args = sys.argv[1:]
    if not args:
        print(__doc__)
        return

    cmd = args[0]

    if cmd == "collect":
        cmd_collect()
    elif cmd == "features":
        cmd_features()
    elif cmd == "train":
        resume = "--resume" in args
        cmd_train(resume=resume)
    elif cmd == "dashboard":
        port = int(args[1]) if len(args) > 1 else 8765
        cmd_dashboard(port=port)
    elif cmd == "backtest":
        gen = None
        quiet = "--quiet" in args
        flat_stake = None
        i = 1
        while i < len(args):
            a = args[i]
            if a == "--gen" and i + 1 < len(args):
                gen = int(args[i + 1]); i += 2
            elif a.startswith("--gen="):
                gen = int(a.split("=")[1]); i += 1
            elif a == "--flat-stake" and i + 1 < len(args):
                flat_stake = float(args[i + 1]); i += 2
            elif a.startswith("--flat-stake="):
                flat_stake = float(a.split("=")[1]); i += 1
            else:
                i += 1
        cmd_backtest(gen=gen, verbose=not quiet, flat_stake=flat_stake)
    elif cmd == "bot":
        cmd_bot()
    elif cmd == "test":
        cmd_test()
    else:
        print(f"Commande inconnue : {cmd}")
        print(__doc__)


if __name__ == "__main__":
    # Guard requis sur Windows pour ProcessPoolExecutor (multiprocessing)
    import multiprocessing
    multiprocessing.freeze_support()
    main()
