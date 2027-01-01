# SQL-RAG-2025 (v1.0.0)

برنامه دسکتاپ **۱۰۰٪ آفلاین** با **Python 3.13** و **PySide6** برای بردارسازی (Embedding) داده‌های جداول **SQL Server** و ذخیره آن‌ها به صورت بومی `VECTOR(n)` در **SQL Server 2025** (در همان سرور منبع یا یک سرور مقصد مجزا).

## امکانات کلیدی

- **تنظیم سیکوئل‌سرور منبع و مقصد (Source & Destination SQL Server)**:
  - امکان اتصال به هر سیکوئل‌سرور منبع (SQL Login یا Windows Trusted Connection).
  - امکان ذخیره وکتورها در **همان سیکوئل‌سرور منبع** (گزینه پیش‌فرض) یا در یک **سیکوئل‌سرور مقصد مجزا**.
  - ایجاد خودکار جداول برداری بومی SQL Server 2025 (`SqlVectorRuns`، `SqlRowVectors`، `SqlRowChunks`، `v_SearchableSqlVectors`، `sp_SearchSqlVectors`) با بررسی تطابق بُعد بردار `VECTOR(n)` و پیش‌نمایش اسکریپت T-SQL.
- **انتخاب پویا و دقیق جداول و ستون‌ها**:
  - بارگذاری لیست جداول (و به صورت اختیاری Viewها) از سیکوئل‌سرور منبع همراه با تعداد رکورد و کلید اصلی (PK).
  - انتخاب **یک یا چند جدول** از منبع.
  - انتخاب **یک یا چند ستون** از هر جدول برای امبد، به همراه امکان انتخاب ستون کلید (Key) و شرط `WHERE` اختیاری برای هر جدول.
- **انتخاب بین مدل‌های امبدینگ (مشابه RAG-2025)**:
  - `Ollama` محلی / شبکه داخلی (`bge-m3`, `nomic-embed-text`, ...)
  - سرور `vLLM` اوبونتو — `EmbeddingGemma 2` (پشتیبانی از Matryoshka ۷۶۸ / ۵۱۲ / ۲۵۶ / ۱۲۸ و Task Prompt)
  - پوشه محلی `Sentence-Transformers / HuggingFace` (کاملاً آفلاین)
  - سرور محلی `OpenAI-Compatible` (LM Studio / llama.cpp / vLLM)
  - مدل تست آفلاین داخلی (`offline_test_hash`) برای تست بدون نیاز به GPU/Ollama
- **کنترل کامل عملیات (مشابه RAG-2025)**:
  - **توقف موقت (Pause)** با تراکنش اتمیک در سطح دسته قطعات
  - **ادامه دقیق از نقطه توقف (Resume)** هم در همان جلسه و هم پس از بستن و باز کردن مجدد برنامه
  - **امبد تغییریافته‌ها / شروع مجدد هوشمند (Delta / Smart Restart)** با اثرانگشت `SHA-256` روی مقادیر ستون‌های انتخاب‌شده (رد کردن رکوردهای بدون تغییر، بروزرسانی خودکار رکوردهای تغییریافته و امبد رکوردهای جدید)
  - **تلاش مجدد خطاها (Retry Failed)** و **بازسازی کامل (Force Rebuild)**
  - **تست جستجوی برداری (Vector Search)** در داخل برنامه با `VECTOR_DISTANCE('cosine', ...)`

## اجرا از سورس (Python 3.13)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

## ساخت فایل اجرایی ویندوز (Windows EXE)

```bash
pip install -r requirements.txt "pyinstaller>=6.11.0,<7.0.0"
pyinstaller --clean --noconfirm packaging/sql_rag_2025.spec
```

فایل اجرایی نهایی در `dist/SqlRag2025.exe` تولید می‌شود و همچنین از طریق GitHub Actions هنگام انتشار تگ (مانند `V.1.0.0`) به صورت خودکار ساخته و در بخش **Releases** منتشر می‌گردد.
