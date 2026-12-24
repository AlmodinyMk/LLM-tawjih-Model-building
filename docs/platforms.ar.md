<div dir="rtl">

# المنصات التي تعمل مع توجيه

[English](platforms.md)

يعمل توجيه 0.20.0 مع هذه المنصات كما صدر، دون أي إضافة. المزوّد اسمٌ في
`providers.json` (يُضاف بـ`tawjih.py provider add`)، والتتبّعات تذهب إلى حيث
تحدّد متغيرات البيئة. المفاتيح تبقى في متغيرات البيئة ولا تُكتب على القرص أبداً.

> **إفصاح.** بعض الروابط أدناه روابط إحالة للمؤلف. حيث تعطي المنصة المستخدمَ
> الجديد شيئاً عند التسجيل عبرها يُذكر ذلك، وحيث لا تعطيه شيئاً يُذكر ذلك أيضاً.
> قد يحصل المؤلف على رصيد أو عمولة مما تنفقه. ويعمل توجيه بالطريقة نفسها
> سواء استعملتها أم لا.

## واجهات الاستدلال (متوافقة مع OpenAI)

كل واحدة منها من نوع `openai` بعنوانها الخاص. اختر النموذج من قائمة نماذج
المنصة نفسها؛ الأسماء أدناه أمثلة فقط.

| المنصة | `--base-url` | متغير المفتاح (الاسم باختيارك) |
|---|---|---|
| Together AI | `https://api.together.ai/v1` | `TOGETHER_API_KEY` |
| Groq | `https://api.groq.com/openai/v1` | `GROQ_API_KEY` |
| OpenRouter | `https://openrouter.ai/api/v1` | `OPENROUTER_API_KEY` |
| Fireworks AI | `https://api.fireworks.ai/inference/v1` | `FIREWORKS_API_KEY` |

</div>

```
export GROQ_API_KEY=...
tawjih.py provider add groq --kind openai --base-url https://api.groq.com/openai/v1 \
    --api-key-env GROQ_API_KEY --model llama-3.3-70b-versatile
tawjih.py provider test groq
tawjih.py provider fallback local groq      # المحلي أولاً، وGroq إن فشل
```

<div dir="rtl">

لا يوجد اليوم لأيٍّ من هذه الأربع كود خصم عام للمستخدمين الجدد.

## سحابات المعالجات الرسومية (خادم نموذجك الخاص)

على RunPod أو Lambda أو Vast.ai تستأجر جهازاً، وتشغّل عليه خادم نموذج (Ollama،
أو vLLM أو SGLang أو llama.cpp ...)، وتوجّه توجيه إليه.

الطريقة الآمنة نفق SSH، فلا يُفتح الخادم للإنترنت أبداً:

</div>

```
# على الجهاز المستأجر
ollama serve &            # يستمع على 127.0.0.1:11434
ollama pull qwen2.5:7b

# على جهازك
ssh -N -L 11434:localhost:11434 USER@HOST -p PORT     # من سطر SSH في المنصة
tawjih.py provider add gpu --kind ollama --base-url http://localhost:11434 --model qwen2.5:7b
tawjih.py provider set gpu --num-ctx 32768
tawjih.py provider test gpu
```

<div dir="rtl">

خادم vLLM المشغَّل بـ`--api-key` يكون من نوع `openai` بدلاً من ذلك، على
`http://localhost:8000/v1` عبر النفق. لا تفتح منفذ Ollama للعموم: Ollama ليس
له مفاتيح خاصة به.

| المنصة | ما يحصل عليه المستخدم الجديد | الرابط |
|---|---|---|
| RunPod | رصيد بين 5 و500 دولار بعد أن تنفق أول 10 دولارات (برنامج الإحالة في RunPod؛ ويحصل المؤلف على مثله وعلى عمولة تُدفع رصيداً) | https://runpod.io?ref=yja8yq2j |
| Lambda | لا شيء عبر رابط. يمكن للباحثين التقدّم بأنفسهم لمنحة Lambda البحثية. | https://lambda.ai |
| Vast.ai | لا شيء إضافي: برنامج الإحالة في Vast لا يعطي المستخدم الجديد مكافأة | https://vast.ai |

أوقف الجهاز أو احذفه عند الانتهاء: هذه المنصات تحاسب ما دام يعمل، وبعضها يحاسب
على التخزين وهو متوقف.

## التتبّع والمراقبة

| المنصة | مع توجيه 0.20.0 |
|---|---|
| Langfuse (سحابي أو مستضاف ذاتياً) | مدمج. اضبط `LANGFUSE_PUBLIC_KEY` و`LANGFUSE_SECRET_KEY` و`LANGFUSE_HOST`، ثم `run --trace` (أو `TAWJIH_TRACE=1`). |
| Helicone | كمزوّد: بوابته (AI Gateway) متوافقة مع OpenAI. `provider add helicone --kind openai --base-url https://ai-gateway.helicone.ai/v1 --api-key-env HELICONE_API_KEY --model ...`، فيسجّل Helicone كل استدعاء. |
| Weights & Biases (Weave) | **ليس بعد.** Weave يستقبل تتبّعات OpenTelemetry بصيغة protobuf فقط، وتوجيه يرسل OTLP بصيغة JSON (بالمكتبة القياسية وحدها). |
| أي جامع OTLP/HTTP آخر يقبل JSON | `TAWJIH_OTLP_ENDPOINT` (عنوان التتبّعات كاملاً) و`TAWJIH_OTLP_HEADERS` (`name=value,name=value`). |

لا يُتتبَّع شيء ما لم تطلب، وتُحترم سياسة المشروع، و`TAWJIH_TRACE_CONTENT=0`
يرسل الأسماء والأوقات والنماذج والأعداد فقط.

شروط برامج كل منصة تتغيّر. رُوجعت هذه الصفحة في 2026-12-24؛ راجع صفحة المنصة
نفسها قبل أن تعتمد على عرض.

</div>
