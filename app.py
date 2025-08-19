# app.py
import os
from pathlib import Path

import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf

# تقليل رسائل TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

# إعداد الصفحة
st.set_page_config(page_title="المساعد الطبي الذكي", page_icon="⚕️", layout="wide")

# ======== تنسيق مرئي احترافي (CSS) ========
st.markdown("""
<style>
:root { --card-bg:#ffffff; --accent:#0ea5e9; --warn:#f59e0b; --ok:#10b981; }
html, body, [class*="css"] { font-family: "Tajawal", sans-serif; }
.block-container { padding-top: 1.5rem; padding-bottom: 2rem; }
footer {visibility: hidden;}  # إخفاء تذييل ستريملت الافتراضي
#MainMenu {visibility: hidden;}

.alert-card {
  border-radius: 16px; padding: 14px 18px; background: #fff7ed; border: 1px solid #fed7aa;
}
.card {
  border-radius: 18px; background: var(--card-bg); padding: 20px; border: 1px solid #e5e7eb;
  box-shadow: 0 4px 14px rgba(0,0,0,0.06);
}
.card h3 { margin-top: 0; }
.stButton>button {
  border-radius: 12px; padding: 0.6rem 1rem; font-weight: 700;
  border: 1px solid #e5e7eb;
}
table { border-radius: 12px; overflow: hidden; }
</style>
""", unsafe_allow_html=True)

# ======== إعدادات عامة ========
IMG_SIZE = 224
MODEL_PATH = Path("resnet50_model_Malek.h5")

ARABIC_LABELS = {
    0: "طبيعي",
    1: "حبّ الشباب",
    2: "التقرّن السفعي",
    3: "إكزيما",
    4: "تصبّغات",
    5: "الوردية",
    6: "تجاعيد",
}

# ======== ترويسة و تنويه واضح ========
col_head1, col_head2 = st.columns([1, 2], vertical_alignment="center")
with col_head1:
    st.markdown("## ⚕️🧠 المساعد الطبي الذكي")
with col_head2:
    st.caption("مشروع مساعد طبي ذكي – واجهة عربية مبسّطة")

st.markdown(
    """
<div class="alert-card">
<strong>تنويه مهم جدًا:</strong> هذا البرنامج <u>مساعد طبي ذكي</u>، وليس أداة تشخيص طبي.
لا يعتمد عليه لاتخاذ قرارات صحية. إذا كانت لديك أعراض فعلية أو قلق طبي،
<strong>يجب زيارة الطبيب أو المختص فورًا</strong>.
</div>
""",
    unsafe_allow_html=True,
)

# ======== تحميل النموذج (مع كاش) ========
@st.cache_resource(show_spinner=False)
def load_model(path: Path):
    return tf.keras.models.load_model(path, compile=False)

model = None
if MODEL_PATH.exists():
    try:
        model = load_model(MODEL_PATH)
    except Exception as e:
        st.error(f"تعذّر تحميل النموذج: {e}")
else:
    st.error("لم يتم العثور على ملف النموذج 'resnet50_model_Malek.h5'. الرجاء وضع الملف في نفس مجلد التطبيق.")
    st.stop()

# ======== دوال المعالجة والتنبؤ ========
def preprocess_image(pil_img: Image.Image) -> np.ndarray:
    """تهيئة الصورة للنموذج: RGB → 224x224 → تطبيع [0,1] → (1, H, W, C)."""
    img = pil_img.convert("RGB").resize((IMG_SIZE, IMG_SIZE))
    arr = np.asarray(img, dtype="float32") / 255.0
    return np.expand_dims(arr, axis=0)

def predict_image(pil_img: Image.Image):
    arr = preprocess_image(pil_img)
    preds = model.predict(arr, verbose=0)
    class_id = int(np.argmax(preds, axis=1)[0])
    confidence = float(np.max(preds))
    probs = preds[0].tolist()
    return class_id, confidence, probs

# ======== الشريط الجانبي ========
with st.sidebar:
    st.header("ℹ️ عن المشروع")
    st.write(
        "- تعليم الذكاء الاصطناعي في الصحة بطريقة مبسطة.\n"
        "- يعرض تصنيفًا مبدئيًا لحالات البشرة مع درجة الثقة.\n"
        "- يعرض نصائح عامة للعناية بالبشرة.\n"
    )
    st.divider()
    st.write("**التقنيات:** TensorFlow، Python، Streamlit")

# ======== التخطيط العام: عمودان ========
left, right = st.columns([1, 1], gap="large")

with left:
    st.subheader("① ارفع صورة الوجه/البشرة")
    uploaded_image = st.file_uploader("⬆️ اختر صورة (PNG أو JPG)", type=["png", "jpg", "jpeg"])
    preview_container = st.container()

    pil = None
    if uploaded_image is not None:
        try:
            pil = Image.open(uploaded_image)
            with preview_container:
                st.image(pil, caption="📷 الصورة التي اخترتها", use_container_width=True)
        except Exception:
            st.error("ملف الصورة غير صالح. الرجاء اختيار صورة PNG/JPG صالحة.")
            pil = None
    else:
        st.info("لم يتم رفع صورة بعد. ارفع صورة واضحة للوجه/البشرة للبدء.")

with right:
    st.subheader("② التحليل والنتائج")
    result_box = st.container()
    details_tabs = st.container()

    analyze = st.button("🔍 تحليل الصورة", type="primary", use_container_width=True, disabled=(pil is None))
    if analyze and pil is not None:
        with st.spinner("جاري التحليل..."):
            class_id, conf, probs = predict_image(pil)

        predicted_label = ARABIC_LABELS.get(class_id, str(class_id))
        with result_box:
            st.markdown('<div class="card">', unsafe_allow_html=True)
            st.markdown("### 🎯 النتيجة")
            colA, colB = st.columns(2)
            with colA:
                st.metric(label="التصنيف المتوقع", value=predicted_label)
            with colB:
                st.metric(label="درجة الثقة", value=f"{conf:.1%}")

            # رسائل ذكية حسب الحالة
            if predicted_label == "طبيعي":
                st.success("✅ يبدو أن البشرة طبيعية. مع ذلك، احرص دائمًا على العناية بها.")
            else:
                st.warning(
                    f"⚠️ قد تكون هناك حالة مثل: **{predicted_label}**. "
                    "ننصح بزيارة طبيب الجلدية للتأكد والحصول على استشارة مناسبة."
                )
            st.markdown("</div>", unsafe_allow_html=True)

        with details_tabs:
            tabs = st.tabs(["📊 تفاصيل الاحتمالات", "💡 نصائح عامة (تعليمي فقط)"])
            with tabs[0]:
                for i, p in enumerate(probs):
                    label = ARABIC_LABELS.get(i, str(i))
                    st.write(f"**{label}** — {p:.1%}")
                    st.progress(min(max(p, 0.0), 1.0))
            with tabs[1]:
                st.info(
                    "- اغسل الوجه بلطف مرتين يوميًا.\n"
                    "- تجنّب العبث بالحبوب حتى لا تترك آثارًا.\n"
                    "- استخدم واقي شمس مناسب بعد استشارة مختص.\n"
                    "- اشرب ماء كافي ونم جيدًا.\n"
                    "- راجع طبيب الجلدية عند وجود أعراض مستمرة أو مقلقة."
                )

# ======== تذييل واضح ========
st.divider()
st.caption("© مشروع مساعد طبي ذكي – ليس أداة تشخيص. يرجى مراجعة الطبيب عند الحاجة.")
