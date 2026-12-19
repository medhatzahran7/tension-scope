# مقياس التوتر — TensionScope

**مراية ذكية للتمرين الذاتي: شوف نفسك وانت بتتكلم.**
اتكلم براحتك من غير حد زمني (الجلسة مفتوحة وانت اللي بتوقفها)، كأنك في مقابلة شغل أو بتعرض فكرة أو بتسجّل محتوى، وموديلات
ذكاء اصطناعي حقيقية شغالة جوه متصفحك هتوريك نبرة صوتك ووقفاتك وتعبيرات وشك،
وتديك ملاحظات تدريبية على أدائك انت: فين صوتك علي، وفين وقفت، ووشك كان
مشدود امتى. والحكم في الآخر دايمًا: **غير حاسم — التوتر مش كذب.**

لمين المشروع ده؟
- اللي بيتمرن على الكلام: مقابلة، عرض تقديمي، أو صناعة محتوى.
- اللي بيبيع وعايز يراجع أداءه وهو بيقدّم منتجه.
- اللي بيتعلم ذكاء اصطناعي بالعربي من كود مفتوح المصدر شغال فعليًا.
- إثبات شغل عملي لصاحب المشروع قدام العملاء والشركات.

> الأداة دي مراية لتمرينك الذاتي بس. مش كاشف كذب، وممنوع استخدامها للحكم
> على غيرك، أو في توظيف أو تحقيق أو أي قرار يخص بني آدم.

## ايه اللي بيحصل فعلًا؟

### 1. موديل وجه حقيقي — MediaPipe Face Landmarker
- المكتبة: `@mediapipe/tasks-vision` (Google، ترخيص Apache-2.0)
- الموديل: `face_landmarker.task` (float16، حوالي 3.8MB، بيتنزّل مرة ويتخزّن)
- المخرجات الفعلية: 478 نقطة ثلاثية الأبعاد على الوش + 52 درجة تعبير
  (blendshapes: رمش، حواجب، فك، ابتسامة…) لحظيًا من الكاميرا.
- الواجهة بتعرض أهم الدرجات بقيمها الفعلية من الموديل.
- مؤشر «توتر الوجه» مشتق من الدرجات بمعادلة معلنة (مش مخرج موديل):

```
faceTension = 100 × (
    0.30 × متوسط(browDownLeft, browDownRight)
  + 0.15 × browInnerUp
  + 0.20 × متوسط(mouthPressLeft, mouthPressRight)
  + 0.15 × متوسط(noseSneerLeft, noseSneerRight)
  + 0.10 × jawOpen
  + 0.10 × متوسط(eyeBlinkLeft, eyeBlinkRight)
)
```

- لو الموديل ما اتحمّلش (شبكة/جهاز)، الوضع الاحتياطي بيقيس حركة الإطار بس
  وبيقول كده صراحة في الواجهة — مفيش قياس مخترع.

### 2. موديل مشاعر صوت حقيقي — wav2vec2 عبر Transformers.js
- الموديل: `onnx-community/wav2vec2-base-Speech_Emotion_Recognition-ONNX`
  (نسخة ONNX من `DunnBC22/wav2vec2-base-Speech_Emotion_Recognition`، ترخيص Apache-2.0)
- الحجم: حوالي 95MB (q8 quantized)، بيتنزّل مرة واحدة عند ضغط زر
  «فعّل موديل الصوت» وبيتخزّن في متصفحك.
- بيشتغل في Web Worker على تسجيل جلسة القياس (16kHz mono) وبيعرض توزيع
  احتمالات 6 مشاعر كاملًا: غضب، اشمئزاز، خوف، سعادة، محايد، حزن.
- **حدوده بصراحة:** متدرب غالبًا على كلام تمثيلي إنجليزي، فنتائجه على العربي
  إشارة تقريبية مش حكم على مشاعر حد، وبالتأكيد مش كشف كذب.
- **ليه مش موديل عربي جاهز؟** اختبرنا فعليًا الموديلات العربية المتاحة على
  Hugging Face (`ahmmedasaad2772/wav2vec2-base-arabic_speech_emotion_recognition`
  و`Sober-Migo/EYASE_5e5b8`) على سرد مصري حقيقي ومقاطع مولّدة بمشاعر مختلفة:
  الأول قرأ السرد المحايد خوف/حزن بثقة 0.53–0.94 و«محايد» حوالي 1٪، والتاني
  قرأه غضب في أغلب المقاطع. الموديل الحالي كان الأقرب (سعادة أولًا في 4 من 5
  مقاطع سرد حماسي)، ففضل هو مع التنبيه الصادق لحد ما يتوفر موديل عربي
  متدرب ومقيّم بجد.
- الجلسات الطويلة بتتحلل على نوافذ صوتية 10 ثواني موزعة على التسجيل
  (بحد أقصى 12 نافذة) وبيتاخد متوسط التوزيعات.

### وضع تحليل الشاشة (الكاميرا الخلفية)
زر «الكاميرا الخلفية — وضع تحليل الشاشة» بيبدّل الكاميرا عشان توجّه موبايلك
لمذيع على التليفزيون وتتابع أسلوب تقديمه: نبرته ووقفاته وتوتره، بهدف التعلم
منه. ده تحليل أسلوب تقديم، مش حكم على صدق المذيع، والنتيجة دايمًا:
**غير حاسم — التوتر مش كذب.** فيه زر تقريب رقمي لو الكاميرا والمتصفح
بيدعموه، وإلا قرّب الموبايل بنفسك من الشاشة.

### 3. قياسات صوتية مساعدة (DSP — مش موديل)
حدة الصوت (pitch بالارتباط الذاتي autocorrelation)، الوقفات، ومستوى الصوت
بتتحسب بتحليل الموجة الصوتية مباشرة عبر Web Audio، وموسومة في الواجهة
«قياس صوتي» عشان ما تتقدّمش على إنها ذكاء اصطناعي.

عدّاد «تكرار الكلام» معطّل عمدًا: تحويل الكلام لنص في أغلب المتصفحات بيبعت
الصوت لخوادم الشركة، وده ضد وعد الخصوصية.

### 4. الوضع التجريبي
بيانات مولّدة وموسومة «بيانات تجريبية — مش موديل» عشان تشوف الشكل من غير
كاميرا ولا مايك. لا يُقدَّم أبدًا كأنه قياس أو موديل.

## الخصوصية

- الكاميرا والمايك بإذنك بس، وكل المعالجة محلية في متصفحك.
- مفيش صوت ولا صورة بيترفعوا أو يتخزنوا أو يتبعتوا لأي جهة.
  اللي بيتنزّل هو الموديلات لجهازك، مش بياناتك لبره.
- مفيش حسابات، مفيش تتبع، مفيش مفاتيح API.

## العلم والقانون

- البشر بيفرّقوا الكذب من الحقيقة بدقة 54٪ في المتوسط (تحليل تجميعي
  لـ206 دراسة)، يعني أعلى من الصدفة بحاجة بسيطة. إشارات التوتر مش دليل كذب.
- قانون الذكاء الاصطناعي في الاتحاد الأوروبي بيمنع من 2 فبراير 2025 استخدام
  الذكاء الاصطناعي لاستنتاج مشاعر الناس في الشغل والتعليم، إلا لأغراض طبية
  أو أمان.

## التشغيل محليًا

المشروع static بالكامل (HTML/CSS/JS)، بس الكاميرا والمايك والـWorkers
محتاجين سياق آمن، فشغّله عبر خادم محلي مش فتح الملف مباشرة:

```bash
cd tension-scope
python3 -m http.server 8000
# افتح http://localhost:8000
```

اختبارات منطق القياس:

```bash
node tests/metrics.test.mjs
```

## النشر على GitHub Pages (لاحقًا)

1. ارفع المشروع لمستودع عام على GitHub.
2. من إعدادات المستودع: Pages ← النشر من فرع `main` والمجلد الجذر `/`.
3. الصفحة هتشتغل على HTTPS، فالكاميرا والمايك والموديلات هيشتغلوا مباشرة.

## الترخيص

MIT — شوف ملف [LICENSE](LICENSE).
المكتبات والموديلات المستخدمة بتراخيصها: MediaPipe (Apache-2.0)،
Transformers.js (Apache-2.0)، وموديل wav2vec2 للمشاعر (Apache-2.0).

---

# TensionScope (English)

**A smart mirror for self-training: see yourself while you speak.**
Talk as long as you like (open-ended session, you press stop) as if in a job interview, a pitch, or recording content;
real ML models running locally in your browser show your voice pitch, pauses,
and facial expressions, and give you coaching notes on your own performance —
where your voice rose, where you paused, when your face tensed. The verdict
is always **inconclusive — tension is not lying.**

Who is it for? People practising speaking (interviews, presentations,
content), sellers reviewing their pitch, Arabic speakers learning AI from
working open-source code, and as practical proof of work for its author.

> A mirror for your own practice only. Not a lie detector. Never use it to
> judge other people, or for hiring, interrogation, or any decision about a
> person.

## What actually runs

1. **Real face model — MediaPipe Face Landmarker** (`@mediapipe/tasks-vision`,
   Apache-2.0; model ~3.8MB). Outputs 478 3D landmarks + 52 blendshape
   scores in real time. The UI shows the actual scores; the "face tension"
   index is derived with the declared formula above (Arabic section) — it is
   our educational interpretation, not a model output. If the model cannot
   load, an honest fallback measures frame motion only and says so.
2. **Real speech-emotion model — wav2vec2 via Transformers.js**
   (`onnx-community/wav2vec2-base-Speech_Emotion_Recognition-ONNX`, Apache-2.0,
   ~95MB q8, downloaded once on explicit user request, cached by the
   browser). Runs in a Web Worker on the 16kHz session recording and shows
   the full 6-class distribution (angry, disgust, fear, happy, neutral, sad).
   Honest limit: trained mostly on acted English speech, so Arabic results
   are a rough signal, not a judgement — and never lie detection.
3. **Auxiliary DSP measurements (not a model):** pitch (autocorrelation),
   pauses, and level via Web Audio, labelled as measurements in the UI.
   Word-repetition counting is deliberately disabled because browser speech
   recognition usually sends audio to a vendor's servers.
4. **Demo mode:** generated data, clearly labelled "demo data — not a model".

## Privacy

Camera/mic only with your permission; all processing is local. No audio or
video is uploaded, stored, or sent anywhere — models download to your
device, your data never leaves it. No accounts, no tracking, no API keys.

## Science and law

Humans tell lies from truths at ~54% accuracy on average (meta-analysis of
206 studies) — barely above chance. Since 2 February 2025, the EU AI Act
prohibits AI emotion inference in workplaces and education, except for
medical and safety purposes.

## Run locally

Fully static, but camera/mic/workers need a secure context:

```bash
cd tension-scope
python3 -m http.server 8000
# open http://localhost:8000
node tests/metrics.test.mjs   # measurement-logic tests
```

## Deploy to GitHub Pages (later)

Push to a public repo, then Settings → Pages → deploy from `main`, root
folder. HTTPS makes camera/mic/models work directly.

## Experimental — help us build an Egyptian voice-emotion model

This is an experimental open project. The current voice model was not trained
on Egyptian Arabic, and ready Arabic models we tested performed worse on real
Egyptian speech. We are building our own consented Egyptian dataset instead.

- Record your voice (50 Egyptian sentences, on your device only):
  https://medhatzahran7.github.io/tension-scope/record.html
- Developers: issues and pull requests are welcome. See
  [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT — see [LICENSE](LICENSE). Libraries/models keep their own licenses:
MediaPipe (Apache-2.0), Transformers.js (Apache-2.0), wav2vec2 emotion
model (Apache-2.0).
