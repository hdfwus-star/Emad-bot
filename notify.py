"""
تنبيهات تيليجرام (اختيارية). إذا ما فيه TELEGRAM_TOKEN و TELEGRAM_CHAT_ID البوت يكمل عادي.

الإعداد:
  1) في تيليجرام كلّم @BotFather واكتب /newbot → ياخذ اسم → يعطيك TOKEN
  2) افتح البوت الجديد واضغط Start واكتب له أي رسالة
  3) افتح  https://api.telegram.org/bot<TOKEN>/getUpdates  وخذ رقم "chat":{"id": ...}
  4) أضف TELEGRAM_TOKEN و TELEGRAM_CHAT_ID في GitHub Secrets
"""
import os

import requests

TOKEN = os.environ.get("TELEGRAM_TOKEN", "")
CHAT = os.environ.get("TELEGRAM_CHAT_ID", "")


def notify(text: str) -> bool:
    if not (TOKEN and CHAT):
        return False
    try:
        r = requests.post(f"https://api.telegram.org/bot{TOKEN}/sendMessage",
                          data={"chat_id": CHAT, "text": f"🤖 عماد بوت\n{text}"}, timeout=10)
        return r.ok
    except Exception:
        return False
