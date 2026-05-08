"""
Bot Telegram — notifications d'opportunités avec boutons de suivi.
"""

import asyncio
import logging
from datetime import datetime

import yaml
from telegram import Bot, InlineKeyboardButton, InlineKeyboardMarkup, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    ContextTypes,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def load_config() -> dict:
    with open("config.yaml", "r") as f:
        return yaml.safe_load(f)


BET_TYPE_LABELS = {
    0: "Vainqueur J1",
    1: "Vainqueur J2",
    2: "Over jeux",
    3: "Under jeux",
    4: "J1 gagne set 1",
    5: "J2 gagne set 1",
    6: "Passer",
}

CONFIDENCE_EMOJI = {
    (0.80, 1.00): "🔥",
    (0.70, 0.80): "✅",
    (0.65, 0.70): "👀",
}


def _confidence_emoji(conf: float) -> str:
    for (low, high), emoji in CONFIDENCE_EMOJI.items():
        if low <= conf < high:
            return emoji
    return "⚪"


def format_opportunity(match: dict, decision: dict) -> str:
    """Formate un message de notif pour un match avec sa décision."""
    conf = decision["confidence"]
    bet_type = decision["bet_type"]
    stake_pct = decision["stake_pct"] * 100

    bet_label = BET_TYPE_LABELS.get(bet_type, "?")
    emoji = _confidence_emoji(conf)

    lines = [
        f"{emoji} *Opportunité détectée*",
        f"",
        f"🎾 *{match.get('player1', '?')}* vs *{match.get('player2', '?')}*",
        f"📅 {match.get('date', 'Aujourd\'hui')}  |  🏟 {match.get('tournament', '?')}",
        f"🌍 Surface : {match.get('surface', '?')}",
        f"",
        f"📊 *Analyse du réseau*",
        f"  Pari conseillé : *{bet_label}*",
        f"  Confiance      : *{conf:.0%}*",
        f"  Mise suggérée  : *{stake_pct:.1f}% de ta bankroll*",
        f"",
        f"💰 Cotes disponibles :",
        f"  {match.get('player1', 'J1')} : {match.get('odds_p1', '?')}",
        f"  {match.get('player2', 'J2')} : {match.get('odds_p2', '?')}",
        f"",
        f"_C'est toi qui décides de parier ou non._",
    ]
    return "\n".join(lines)


def format_session_summary(bankroll_start: float, bankroll_end: float,
                            n_bets: int, n_wins: int) -> str:
    roi = (bankroll_end - bankroll_start) / bankroll_start * 100
    emoji = "📈" if roi >= 0 else "📉"
    return (
        f"{emoji} *Résumé de session*\n\n"
        f"  Bankroll départ : {bankroll_start:.2f}€\n"
        f"  Bankroll fin    : {bankroll_end:.2f}€\n"
        f"  ROI             : {roi:+.1f}%\n"
        f"  Paris joués     : {n_bets}  (gagnés : {n_wins})\n"
    )


class TennisBettingBot:

    def __init__(self, config: dict | None = None):
        if config is None:
            config = load_config()
        self.config = config
        self.token = config["telegram"]["token"]
        self.chat_id = str(config["telegram"]["chat_id"])
        self.app = Application.builder().token(self.token).build()
        self._register_handlers()

    def _register_handlers(self):
        self.app.add_handler(CommandHandler("start", self._cmd_start))
        self.app.add_handler(CommandHandler("status", self._cmd_status))
        self.app.add_handler(CommandHandler("stop", self._cmd_stop))
        self.app.add_handler(CallbackQueryHandler(self._on_button))

    # ── Commandes ────────────────────────────────────────────────────────────

    async def _cmd_start(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text(
            "🎾 *Tennis AI Bot actif*\n\n"
            "Je t'enverrai les opportunités identifiées par le réseau.\n"
            "Tu gardes le contrôle total — c'est toi qui parles.\n\n"
            "Commandes :\n"
            "/status — état du bot\n"
            "/stop — mettre en pause",
            parse_mode="Markdown",
        )

    async def _cmd_status(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        from evolution.trainer import load_best
        try:
            best = load_best(self.config)
            txt = (
                f"✅ *Bot actif*\n"
                f"Modèle fitness : `{best.fitness:.4f}`\n"
                f"Seuil confiance : `{best.confidence_threshold:.0%}`"
            )
        except FileNotFoundError:
            txt = "⚠️ Aucun modèle entraîné. Lance `python main.py train` d'abord."
        await update.message.reply_text(txt, parse_mode="Markdown")

    async def _cmd_stop(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        await update.message.reply_text("⏸ Bot mis en pause. /start pour reprendre.")

    async def _on_button(self, update: Update, ctx: ContextTypes.DEFAULT_TYPE):
        query = update.callback_query
        await query.answer()
        data = query.data

        if data.startswith("note_"):
            # L'utilisateur note manuellement un résultat
            parts = data.split("_")
            result = parts[1]  # "win" ou "loss"
            match_id = parts[2] if len(parts) > 2 else "?"
            emoji = "✅" if result == "win" else "❌"
            await query.edit_message_reply_markup(reply_markup=None)
            await ctx.bot.send_message(
                self.chat_id,
                f"{emoji} Résultat noté pour {match_id}. Merci !",
            )

    # ── Envoi d'une opportunité ───────────────────────────────────────────────

    async def send_opportunity(self, match: dict, decision: dict):
        """Envoie une notif avec boutons pour noter le résultat après le match."""
        text = format_opportunity(match, decision)
        match_id = match.get("id", datetime.now().strftime("%H%M%S"))

        keyboard = InlineKeyboardMarkup([
            [
                InlineKeyboardButton("✅ J'ai gagné", callback_data=f"note_win_{match_id}"),
                InlineKeyboardButton("❌ J'ai perdu", callback_data=f"note_loss_{match_id}"),
            ],
            [InlineKeyboardButton("⏭ Ignoré", callback_data=f"note_skip_{match_id}")],
        ])

        await self.app.bot.send_message(
            chat_id=self.chat_id,
            text=text,
            parse_mode="Markdown",
            reply_markup=keyboard,
        )
        log.info(f"Opportunité envoyée : {match.get('player1')} vs {match.get('player2')}")

    async def send_session_summary(self, bankroll_start: float, bankroll_end: float,
                                    n_bets: int, n_wins: int):
        text = format_session_summary(bankroll_start, bankroll_end, n_bets, n_wins)
        await self.app.bot.send_message(
            chat_id=self.chat_id,
            text=text,
            parse_mode="Markdown",
        )

    async def send_text(self, message: str):
        await self.app.bot.send_message(
            chat_id=self.chat_id,
            text=message,
            parse_mode="Markdown",
        )

    # ── Démarrage ────────────────────────────────────────────────────────────

    def run(self):
        """Lance le bot en mode polling (écoute les commandes /start etc.)."""
        log.info("Bot Telegram démarré.")
        self.app.run_polling()


# ── Envoi ponctuel sans démarrer le polling ───────────────────────────────────

async def _send_once(token: str, chat_id: str, text: str):
    bot = Bot(token=token)
    await bot.send_message(chat_id=chat_id, text=text, parse_mode="Markdown")


def notify(message: str, config: dict | None = None):
    """Utilitaire simple pour envoyer un message depuis n'importe où dans le code."""
    if config is None:
        config = load_config()
    asyncio.run(_send_once(
        config["telegram"]["token"],
        str(config["telegram"]["chat_id"]),
        message,
    ))


if __name__ == "__main__":
    bot = TennisBettingBot()
    bot.run()
