# Screenshots — صور الشاشة

[README](../README.md) · [العربية](../readme_ar.md)

The pictures that used to sit inside the README, gathered here.
Each one is described in English, then in Arabic.

<div dir="rtl">

الصور التي كانت داخل ملف README، مجموعةً هنا. لكل صورة وصف بالإنجليزية ثم بالعربية.

</div>

## Home screen — الشاشة الرئيسية

`tawjih.py` alone, or `tawjih.py home`: the sprout logo, the project in
this folder at a glance and the main commands as cards.

<div dir="rtl">

يعرض `tawjih.py` وحده، أو `tawjih.py home`، شعار النبتة، والمشروع في هذا المجلد في لمحة، والأوامر الرئيسية كبطاقات.

</div>

![The home screen: the sprout logo, the project at a glance and the commands as cards](images/home-screen-0.20.png)

## Running a path — تشغيل مسار

The example path run in the terminal, then run again with `--resume`.

<div dir="rtl">

مسار المثال مُشغَّلاً في الطرفية، ثم مُشغَّلاً مرة أخرى مع `--resume`.

</div>

![The terminal program running the example path across two trees](images/running-terminal-en.png)

The four Linux windows and a side conversation.

<div dir="rtl">

نوافذ لينكس الأربع ومحادثة جانبية.

</div>

![The four Linux windows and a side conversation](images/running-windows-en.png)

In these two pictures the model's answers came over HTTP from a stand-in
that imitates Ollama; everything else is the program's real output.

<div dir="rtl">

في هاتين الصورتين جاءت إجابات النموذج عبر HTTP من خادم بديل يقلّد Ollama؛ وكل ما عدا ذلك مخرجات حقيقية للبرنامج.

</div>

## Architecture — البنية

How Tawjih is built: interfaces, build time, the three-sided file, run
time, the network, evaluation and governance, the training bridge, and
the project on disk.

<div dir="rtl">

كيف يُبنى توجيه: الواجهات، ووقت البناء، والملف ثلاثي الوجوه، ووقت التشغيل، والشبكة، والتقييم والحوكمة، وجسر التدريب، والمشروع على القرص.

</div>

![How Tawjih is built](images/architecture-en.png)

## `tawjih top`

Each core and each GPU's use (GPU0 to GPU3) with their model, memory and
each GPU's memory (VRAM0 to VRAM3), the trees with each file's runs, the
step running now, and the runs with a model server among them.

<div dir="rtl">

كل نواة وانشغال كل بطاقة (GPU0 إلى GPU3) مع نوعها، والذاكرة وذاكرة كل بطاقة (VRAM0 إلى VRAM3)، والأشجار مع تنفيذ كل ملف، والخطوة الجارية، وقائمة التنفيذ وبينها خادم نماذج.

</div>

![tawjih top](images/top-0.17.png)

With a model server chosen: its health, settings, CPU, RAM and GPU
memory, and the end of its log.

<div dir="rtl">

والخادم مختار: صحته وإعداداته ومعالجه وذاكرته وذاكرة البطاقات وآخر سجله.

</div>

![tawjih top with a model server chosen](images/top-server-0.17.png)

The server in these pictures is a stand-in, and the four GPUs come from a
stand-in for `nvidia-smi`: the computer that took them has none. VRAM3 is
red because GPU 3's free memory is below `--min-free`, so `--gpus auto`
would take 0, 1 and 2.

<div dir="rtl">

الخادم في هاتين الصورتين بديل، والبطاقات الأربع تأتي من بديل لـ `nvidia-smi`: الحاسوب الذي التُقطتا عليه لا يملك أياً منها. VRAM3 أحمر لأن الذاكرة الحرة في GPU 3 أقل من `--min-free`، لذا سيأخذ `--gpus auto` الوحدات 0 و1 و2.

</div>

## `tawjih dashboard`

In Arabic, right to left: the processor and GPU models, each core, RAM,
VRAM 0 to 3, GPU 0 to 3, the servers, trees, runs and actions.

<div dir="rtl">

بالعربية من اليمين إلى اليسار: اسم المعالج ونوع البطاقات، وكل نواة، وRAM، وVRAM من 0 إلى 3، وGPU من 0 إلى 3، والخوادم والأشجار والتشغيلات والأفعال.

</div>

![tawjih dashboard in Arabic](images/dashboard-ar-0.17.png)

In English: the same counters, with a run's steps in the details.

<div dir="rtl">

بالإنجليزية: العدّادات نفسها، وخطوات التشغيل في التفاصيل.

</div>

![tawjih dashboard in English](images/dashboard-en-0.17.png)

The four GPUs in these pictures come from a stand-in for `nvidia-smi`;
the computer that took them has none.

<div dir="rtl">

البطاقات الأربع في هاتين الصورتين تأتي من بديل لـ `nvidia-smi`؛ الحاسوب الذي التُقطتا عليه لا يملك أياً منها.

</div>
