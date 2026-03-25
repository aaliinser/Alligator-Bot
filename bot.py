import os
import pandas as pd
import pandas_ta as ta
from telegram import Bot
import asyncio

# === إعدادات الأمان ===
TOKEN = os.getenv('TELEGRAM_TOKEN')
CHAT_ID = os.getenv('CHAT_ID')

# نتأكد من وجود التوكن حتى لا يتعطل البوت
if TOKEN:
    bot = Bot(token=TOKEN)
else:
    bot = None

async def send_signal(message):
    if bot and CHAT_ID:
        try:
            await bot.send_message(chat_id=CHAT_ID, text=message)
        except Exception as e:
            print(f"خطأ في إرسال التليجرام: {e}")

def calculate_strategy(df):
    """
    الخوارزمية الاحترافية: التمساح + سوبر تريند
    """
    try:
        # 1. حساب السعر المتوسط (High + Low) / 2 وهو السر الحقيقي للتمساح
        df['hl2'] = (df['high'] + df['low']) / 2

        # 2. بناء التمساح (الشفاه، الأسنان، الفك) بالانزياح الصحيح (Shift)
        # الفك (13) مزاح 8 شمعات للأمام
        df['Jaw'] = df['hl2'].rolling(window=13).mean().shift(8)
        # الأسنان (8) مزاحة 5 شمعات للأمام
        df['Teeth'] = df['hl2'].rolling(window=8).mean().shift(5)
        # الشفاه (5) مزاحة 3 شمعات للأمام
        df['Lips'] = df['hl2'].rolling(window=5).mean().shift(3)

        # 3. حساب SuperTrend (10, 3)
        st = ta.supertrend(df['high'], df['low'], df['close'], length=10, multiplier=3)
        # نستخرج عمود الاتجاه فقط (1 صاعد، -1 هابط)
        df['ST_Dir'] = st['SUPERTd_10_3.0'] 

        # 4. جلب بيانات آخر شمعة مكتملة
        last_row = df.iloc[-2] # نأخذ الشمعة قبل الأخيرة لأن الأخيرة ما زالت تتحرك
        current_close = last_row['close']

        # === شروط الدخول الاحترافية ===
        
        # شرط الصعود (BUY)
        # الترتيب: السعر > الشفاه > الأسنان > الفك + السوبر تريند صاعد (1)
        buy_condition = (
            current_close > last_row['Lips'] and
            last_row['Lips'] > last_row['Teeth'] and
            last_row['Teeth'] > last_row['Jaw'] and
            last_row['ST_Dir'] == 1
        )

        # شرط الهبوط (SELL)
        # الترتيب: السعر < الشفاه < الأسنان < الفك + السوبر تريند هابط (-1)
        sell_condition = (
            current_close < last_row['Lips'] and
            last_row['Lips'] < last_row['Teeth'] and
            last_row['Teeth'] < last_row['Jaw'] and
            last_row['ST_Dir'] == -1
        )

        # === إصدار الإشارة ===
        if buy_condition:
            return "🚀 إشارة صعود قوية (BUY)\nالاستراتيجية: التمساح + SuperTrend\nالمدة المقترحة: 5 دقائق"
        elif sell_condition:
            return "📉 إشارة هبوط قوية (SELL)\nالاستراتيجية: التمساح + SuperTrend\nالمدة المقترحة: 5 دقائق"
        else:
            return None # السوق متذبذب، لا تفعل شيئاً (التمساح نائم)

    except Exception as e:
        print(f"حدث خطأ في الحسابات: {e}")
        return None

# ملاحظة: هذا الكود يحتاج لدالة جلب البيانات (مثل ccxt) ليعمل بشكل دوري