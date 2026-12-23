import os
import logging
from dotenv import load_dotenv
from telegram import Update
from telegram.ext import ApplicationBuilder, ContextTypes, CommandHandler, MessageHandler, filters
from langchain_core.messages import HumanMessage
from src.agent.graph import mainti_graph

load_dotenv()

logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    level=logging.INFO
)

async def error_handler(update, context):
    import traceback
    print("=== ERREUR COMPLÈTE ===")
    traceback.print_exception(type(context.error), context.error, context.error.__traceback__)

async def start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    await context.bot.send_message(
        chat_id=update.effective_chat.id,
        text="Bonjour ! Je suis MaintiDoc. Posez-moi une question sur la maintenance SAN."
    )

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    print("=== Message reçu :", update.message.text)
    user_message = update.message.text
    chat_id = update.effective_chat.id

    await context.bot.send_chat_action(chat_id=chat_id, action="typing")

    try:
        inputs = {"messages": [HumanMessage(content=user_message)]}
        result = mainti_graph.invoke(inputs)
        agent_response = result["messages"][-1].content
        await context.bot.send_message(chat_id=chat_id, text=agent_response)
    except Exception as e:
        logging.error(f"Erreur lors du traitement du message : {e}")
        await context.bot.send_message(
            chat_id=chat_id,
            text="Désolé, une erreur technique est survenue."
        )

if __name__ == '__main__':
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    if not token:
        print("Erreur : Le token Telegram n'est pas défini dans le fichier .env")
        exit(1)

    application = ApplicationBuilder().token(token).build()

    application.add_handler(CommandHandler('start', start))
    application.add_handler(MessageHandler(filters.TEXT & (~filters.COMMAND), handle_message))
    application.add_error_handler(error_handler)

    print("Bot MaintiDoc (avec Agent) démarré. Appuyez sur Ctrl+C pour arrêter.")
    application.run_polling()