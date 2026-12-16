import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageFilter
from torchvision import models, transforms

# 1. НАЛАШТУВАННЯ СТОРІНКИ ТА СТИЛІВ

st.set_page_config(
    page_title="TrustWound AI — Модуль довіри та ідентифікації уражень",
    page_icon="🛡️",
    layout="wide",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(90deg, #145369 0%, #1e6f8c 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        color: white;
        margin-bottom: 1.2rem;
    }
    .main-header h2 { margin: 0; font-size: 1.5rem; }
    .main-header p { margin: 0.2rem 0 0 0; font-size: 0.9rem; opacity: 0.9; }
    div[data-testid="metric-container"] {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        padding: 12px 15px;
        border-radius: 10px;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h2>🛡️ TrustWound AI — Система оцінювання довіри та ідентифікації уражень</h2>
</div>
""", unsafe_allow_html=True)


# ==============================================================================
# 2. АРХІТЕКТУРА НЕЙРОМЕРЕЖІ MCDropoutResNet (ResNet-18)
# ==============================================================================
class MCDropoutResNet(nn.Module):
    def __init__(self, num_classes: int = 5, dropout_p: float = 0.3, pretrained: bool = False):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.dropout_p = dropout_p
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_p),
            nn.Linear(in_features, num_classes),
        )

    def forward(self, x: torch.Tensor, enable_spatial_dropout: bool = False) -> torch.Tensor:
        if x.dim() == 3:
            x = x.unsqueeze(0)
        return self.backbone(x)


@st.cache_resource
def load_trained_system(weights_path: str = "trust_wound_models.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(weights_path, map_location=device, weights_only=False)

    num_classes = ckpt["num_classes"]
    idx_to_label = ckpt["idx_to_label"]
    optimal_temp = ckpt.get("optimal_temp", 1.54)
    img_size = ckpt.get("img_size", 224)

    base_model = MCDropoutResNet(num_classes=num_classes, pretrained=False).to(device)
    base_model.load_state_dict(ckpt["base_model_state"])
    base_model.eval()

    ensemble_models = []
    for state in ckpt.get("ensemble_states", []):
        m = MCDropoutResNet(num_classes=num_classes, pretrained=False).to(device)
        m.load_state_dict(state)
        m.eval()
        ensemble_models.append(m)

    return device, base_model, ensemble_models, optimal_temp, idx_to_label, img_size


# ==============================================================================
# 3. АЛГОРИТМИ ЯКОСТІ КАДРУ, НЕВИЗНАЧЕНОСТІ, GRAD-CAM ТА ВАЖКОСТІ
# ==============================================================================
def compute_frame_quality(pil_img: Image.Image):
    gray = np.array(pil_img.convert("L"), dtype=np.float32)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    blur_ref = cv2.GaussianBlur(gray, (3, 3), 0)
    hf_noise = float(np.std(gray - blur_ref))
    return lap_var, hf_noise


def apply_synthetic_degradation(pil_img: Image.Image, blur_r: float, noise_sigma: float, contrast_c: float) -> Image.Image:
    img = pil_img.copy()
    if blur_r > 0:
        img = img.filter(ImageFilter.GaussianBlur(radius=blur_r))
    arr = np.array(img, dtype=np.float32) / 255.0
    if contrast_c < 1.0:
        arr = 0.5 + contrast_c * (arr - 0.5)
    if noise_sigma > 0:
        rng = np.random.default_rng(42)
        arr = arr + rng.normal(0.0, noise_sigma, arr.shape)
    return Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8))


def run_inference_mode(mode: str, base_model, ensemble_models, tensor_img: torch.Tensor, temp: float, device):
    x = tensor_img.unsqueeze(0).to(device)
    eps = 1e-12

    if mode == "Deep Ensemble (M=3, Fine-Tuned)" and len(ensemble_models) > 0:
        probs_list, logits_list = [], []
        with torch.no_grad():
            for m in ensemble_models:
                m.eval()
                lg = m(x)
                logits_list.append(lg.squeeze(0).cpu().numpy())
                probs_list.append(F.softmax(lg / temp, dim=1).squeeze(0).cpu().numpy())
        probs_stack = np.stack(probs_list, axis=0)
        mean_probs = np.mean(probs_stack, axis=0)
        mean_logits = np.mean(np.stack(logits_list, axis=0), axis=0)
        entropy = float(-np.sum(mean_probs * np.log(mean_probs + eps)))
        indiv_ent = -np.sum(probs_stack * np.log(probs_stack + eps), axis=1)
        epistemic_mi = float(max(0.0, entropy - np.mean(indiv_ent)))

    elif mode == "MC Dropout (K=20 проходів)":
        probs_list, logits_list = [], []
        base_model.train()  # активуємо Dropout для стохастичних проходів
        with torch.no_grad():
            for _ in range(20):
                lg = base_model(x)
                logits_list.append(lg.squeeze(0).cpu().numpy())
                probs_list.append(F.softmax(lg / temp, dim=1).squeeze(0).cpu().numpy())
        base_model.eval()
        probs_stack = np.stack(probs_list, axis=0)
        mean_probs = np.mean(probs_stack, axis=0)
        mean_logits = np.mean(np.stack(logits_list, axis=0), axis=0)
        entropy = float(-np.sum(mean_probs * np.log(mean_probs + eps)))
        indiv_ent = -np.sum(probs_stack * np.log(probs_stack + eps), axis=1)
        epistemic_mi = float(max(0.0, entropy - np.mean(indiv_ent)))

    elif mode == "Temperature Scaling (T=1.54)":
        base_model.eval()
        with torch.no_grad():
            lg = base_model(x)
            mean_logits = lg.squeeze(0).cpu().numpy()
            mean_probs = F.softmax(lg / temp, dim=1).squeeze(0).cpu().numpy()
        entropy = float(-np.sum(mean_probs * np.log(mean_probs + eps)))
        epistemic_mi = 0.0

    else:  # Baseline CNN (некалібрований Softmax)
        base_model.eval()
        with torch.no_grad():
            lg = base_model(x)
            mean_logits = lg.squeeze(0).cpu().numpy()
            mean_probs = F.softmax(lg, dim=1).squeeze(0).cpu().numpy()
        entropy = float(-np.sum(mean_probs * np.log(mean_probs + eps)))
        epistemic_mi = 0.0

    pred_idx = int(np.argmax(mean_probs))
    max_conf = float(np.max(mean_probs))
    energy_score = float(-np.log(np.sum(np.exp(mean_logits))))

    return {
        "pred_idx": pred_idx,
        "probs": mean_probs,
        "max_conf": max_conf,
        "entropy": entropy,
        "epistemic": epistemic_mi,
        "energy": energy_score,
    }


def generate_wound_focused_heatmap(model, pil_img: Image.Image, tensor_img: torch.Tensor, target_class: int, device, img_size: int = 224, alpha: float = 0.45):
    x = tensor_img.unsqueeze(0).to(device).detach()
    model.eval()
    model.zero_grad()
    acts = {}

    def _hook_fn(name):
        def _hook(_, __, out):
            out.retain_grad()
            acts[name] = out
        return _hook

    h3 = model.backbone.layer3.register_forward_hook(_hook_fn("l3"))
    h4 = model.backbone.layer4.register_forward_hook(_hook_fn("l4"))
    logits = model(x)
    logits[0, target_class].backward()
    h3.remove()
    h4.remove()

    def _cam(a, g):
        w = torch.mean(g, dim=(2, 3), keepdim=True)
        c = np.maximum(torch.sum(w * a, dim=1).squeeze(0).detach().cpu().numpy(), 0.0)
        c = cv2.resize(c.astype(np.float32), (img_size, img_size))
        return c / c.max() if c.max() > 0 else c

    grad_map = 0.60 * _cam(acts["l3"], acts["l3"].grad) + 0.40 * _cam(acts["l4"], acts["l4"].grad)
    grad_map = cv2.GaussianBlur(grad_map, (13, 13), 0)
    if grad_map.max() > 0:
        grad_map /= grad_map.max()

    rgb_u8 = np.array(pil_img.convert("RGB").resize((img_size, img_size)), dtype=np.uint8)
    hsv = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2HSV).astype(np.float32)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0

    red_shift = np.clip((lab[:, :, 1] - 128.0) / 28.0, 0.0, 1.0)
    bruise_shift = np.clip(np.abs(lab[:, :, 2] - 128.0) / 30.0, 0.0, 1.0)
    skin_anomaly = cv2.GaussianBlur(np.clip(0.65 * red_shift + 0.35 * bruise_shift, 0.0, 1.0), (13, 13), 0)
    if skin_anomaly.max() > 1e-8:
        skin_anomaly /= skin_anomaly.max()

    neutral_mask = ((hsv[:, :, 1] / 255.0 < 0.18) & (hsv[:, :, 2] / 255.0 > 0.35)).astype(np.float32)
    neutral_mask = cv2.GaussianBlur(cv2.dilate(neutral_mask, np.ones((13, 13), np.uint8), iterations=1), (15, 15), 0)
    dark_mask = cv2.GaussianBlur((gray < 0.14).astype(np.float32), (15, 15), 0)
    keep_mask = np.clip((1.0 - 0.85 * neutral_mask) * (1.0 - 0.75 * dark_mask), 0.05, 1.0)

    combined = cv2.GaussianBlur((0.60 * grad_map + 0.40 * skin_anomaly) * keep_mask, (11, 11), 0)
    if combined.max() > 1e-8:
        combined /= combined.max()
    heatmap = np.clip((combined - 0.32) / 0.68, 0.0, 1.0).astype(np.float32)

    heatmap_color = cv2.applyColorMap(np.uint8(255 * heatmap), cv2.COLORMAP_JET)
    heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
    overlay = cv2.addWeighted(rgb_u8, 1.0 - alpha, heatmap_color, alpha, 0)
    return heatmap, overlay


def assess_wound_severity(pil_img: Image.Image, heatmap: np.ndarray, pred_class: str):
    img_size = heatmap.shape[0]
    rgb_u8 = np.array(pil_img.convert("RGB").resize((img_size, img_size)), dtype=np.uint8)
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)

    L_ch = lab[:, :, 0] / 255.0
    a_ch = (lab[:, :, 1] - 128.0) / 127.0
    wound_mask = heatmap > 0.50
    area_ratio = float(np.mean(wound_mask))

    if np.any(wound_mask):
        area_score = min(area_ratio / 0.18, 1.0)
        blood_map = np.clip(a_ch * 2.5, 0.0, 1.0) * np.clip(1.15 - L_ch, 0.0, 1.0)
        blood_score = float(np.percentile(blood_map[wound_mask], 85))
        gx = cv2.Sobel(L_ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(L_ch, cv2.CV_32F, 0, 1, ksize=3)
        depth_score = min(float(np.mean(np.sqrt(gx**2 + gy**2)[wound_mask])) * 2.2, 1.0)
    else:
        area_score = blood_score = depth_score = 0.0

    type_mult = {"Bruises": 0.85, "Abrasions": 0.90, "Cut": 1.00, "Burns": 1.10, "Laceration": 1.15}.get(pred_class, 1.0)
    sev_score = float(np.clip((0.40 * area_score + 0.40 * blood_score + 0.20 * depth_score) * type_mult, 0.0, 1.0))
    sev_level = "Високий" if sev_score >= 0.60 else ("Помірний" if sev_score >= 0.30 else "Низький")
    return sev_score, sev_level, area_ratio * 100.0


# ==============================================================================
# 4. ЗАВАНТАЖЕННЯ МОДЕЛЕЙ ТА ІНТЕРФЕЙС КОРИСТУВАЧА
# ==============================================================================
try:
    device, base_model, ensemble_models, optimal_temp, idx_to_label, IMG_SIZE = load_trained_system()
except FileNotFoundError:
    st.error("⚠️ Файл `trust_wound_models.pth` не знайдено! Спочатку збережіть ваги моделей із Jupyter Notebook (Крок 1).")
    st.stop()

with st.sidebar:
    st.header("🧠 Модель та режим оцінки")
    model_mode = st.selectbox(
        "Метод оцінювання невизначеності:",
        [
            "Deep Ensemble (M=3, Fine-Tuned)",
            "MC Dropout (K=20 проходів)",
            "Temperature Scaling (T=1.54)",
            "Baseline CNN (некалібрований)",
        ],
    )
    use_focus_crop = st.checkbox("М'яке кадрування центру (для зовнішніх фото)", value=False)

    st.divider()
    st.subheader("⚙️ Пороги модуля довіри")
    lap_thresh = st.slider("Поріг різкості Лапласіана (T_lap)", 1.0, 50.0, 11.62, 0.1)
    conf_thresh = st.slider("Поріг впевненості (CONF_THRESH)", 0.50, 0.99, 0.90, 0.01)
    epistemic_thresh = st.slider("Поріг епістемічної MI", 0.01, 0.50, 0.10, 0.01)
    entropy_thresh = st.slider("Поріг ентропії (H_pred)", 0.10, 1.50, 0.40, 0.05)

    st.divider()
    st.subheader("🧪 Симуляція деградації кадру")
    blur_r = st.slider("Розмиття за Гауссом (r, px)", 0.0, 8.0, 0.0, 0.5)
    noise_sigma = st.slider("Адитивний шум (σ)", 0.0, 0.18, 0.0, 0.01)
    contrast_c = st.slider("Зниження контрасту (c)", 0.25, 1.0, 1.0, 0.05)
    alpha_map = st.slider("Прозорість теплової карти", 0.15, 0.80, 0.45, 0.05)

uploaded_file = st.file_uploader("📁 Завантажте фотографію ураження для аналізу (JPG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    raw_pil = Image.open(uploaded_file).convert("RGB")
    if use_focus_crop:
        w, h = raw_pil.size
        nw, nh = int(w * 0.78), int(h * 0.78)
        raw_pil = raw_pil.crop(((w - nw) // 2, (h - nh) // 2, (w + nw) // 2, (h + nh) // 2))

    proc_pil = apply_synthetic_degradation(raw_pil, blur_r, noise_sigma, contrast_c)

    eval_transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    tensor_img = eval_transform(proc_pil)

    lap_var, hf_noise = compute_frame_quality(proc_pil)
    metrics = run_inference_mode(model_mode, base_model, ensemble_models, tensor_img, optimal_temp, device)
    pred_class = idx_to_label[metrics["pred_idx"]]
    heatmap, overlay = generate_wound_focused_heatmap(base_model, proc_pil, tensor_img, metrics["pred_idx"], device, IMG_SIZE, alpha=alpha_map)
    sev_score, sev_level, area_pct = assess_wound_severity(proc_pil, heatmap, pred_class)

    # Перевірка правил двоконтурної маршрутизації
    reasons = []
    if lap_var < lap_thresh:
        reasons.append(f"Контур 1 (якість кадру): низька різкість Var(ΔI) = {lap_var:.2f} < {lap_thresh:.2f}")
    if metrics["max_conf"] < conf_thresh:
        reasons.append(f"Контур 2 (невизначеність): впевненість {metrics['max_conf']:.1%} < {conf_thresh:.0%}")
    if metrics["epistemic"] > epistemic_thresh:
        reasons.append(f"Контур 2 (невизначеність): епістемічна MI = {metrics['epistemic']:.4f} > {epistemic_thresh:.4f}")
    if metrics["entropy"] > entropy_thresh:
        reasons.append(f"Контур 2 (невизначеність): ентропія H_pred = {metrics['entropy']:.2f} > {entropy_thresh:.2f}")
    if sev_level == "Високий":
        reasons.append(f"Тріаж-пріоритет: високий ступінь важкості ураження (S_sev = {sev_score:.2f})")

    if len(reasons) == 0:
        st.success(f"✅ **АВТОМАТИЧНИЙ ПРОГНОЗ (Надійно):** Клас ураження — **{pred_class}** ({metrics['max_conf']:.1%}). Підтверджено обома контурами контролю.")
    else:
        reasons_md = "\n".join([f"- {r}" for r in reasons])
        st.error(f"🚨 **ПЕРЕДАТИ ФАХІВЦЮ (Спрацював запобіжник довіри):**\n{reasons_md}")

    # 5 карток з показниками
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Клас / Впевненість", pred_class, f"{metrics['max_conf']:.1%}")
    c2.metric("Різкість Var(ΔI)", f"{lap_var:.2f}", "Норма" if lap_var >= lap_thresh else "Розмиття!", delta_color="normal" if lap_var >= lap_thresh else "inverse")
    c3.metric("Epistemic MI", f"{metrics['epistemic']:.4f}", f"Поріг ≤ {epistemic_thresh}")
    c4.metric("Ентропія H_pred", f"{metrics['entropy']:.3f}", f"Поріг ≤ {entropy_thresh}")
    c5.metric("Важкість рани (S_sev)", f"{sev_level} ({sev_score:.2f})", f"Площа ~{area_pct:.1f}%")

    # 3-панельна візуалізація
    st.subheader("🔬 Візуальна інтерпретація та просторова увага (Grad-CAM + CIELAB)")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.image(proc_pil.resize((IMG_SIZE, IMG_SIZE)), caption="1. Вхідний знімок", use_container_width=True)
    with col2:
        st.image(heatmap, caption="2. Фокусна карта (layer3/4 + LAB фільтр)", use_container_width=True)
    with col3:
        st.image(overlay, caption=f"3. Накладання уваги ({pred_class})", use_container_width=True)

    # Графік розподілу ймовірностей + експорт звіту
    col_chart, col_rep = st.columns([2, 1])
    with col_chart:
        st.subheader("📊 Розподіл ймовірностей по класах")
        df_probs = pd.DataFrame({
            "Клас ураження": [idx_to_label[i] for i in range(len(idx_to_label))],
            "Ймовірність": [float(metrics["probs"][i]) for i in range(len(idx_to_label))],
        }).set_index("Клас ураження")
        st.bar_chart(df_probs)

    with col_rep:
        st.subheader("📄 Протокол рішення")
        report_text = (
            f"ПРОТОКОЛ МОДУЛЯ ДОВІРИ (TrustWound AI)\n"
            f"Файл: {uploaded_file.name}\n"
            f"Метод: {model_mode}\n"
            f"Рішення: {'АВТОМАТИЧНИЙ ПРОГНОЗ' if len(reasons) == 0 else 'ПЕРЕДАТИ ФАХІВЦЮ'}\n"
            f"Клас: {pred_class} ({metrics['max_conf']:.1%})\n"
            f"Epistemic MI: {metrics['epistemic']:.4f}\n"
            f"Ентропія: {metrics['entropy']:.3f}\n"
            f"Різкість Лапласа: {lap_var:.2f} (поріг {lap_thresh})\n"
            f"Важкість ураження: {sev_level} ({sev_score:.2f})\n"
            f"Причини: {'; '.join(reasons) if reasons else 'Відсутні'}"
        )
        st.download_button(
            label="⬇ Завантажити звіт фахівцю (.txt)",
            data=report_text,
            file_name="trust_module_report.txt",
            mime="text/plain",
            use_container_width=True,
        )
else:
    st.info("👆 Завантажте будь-який знімок ураження (наприклад, `cut (3).jpg`, `burns (34).jpg` або `sfsw4545.jpg`), щоб виконати реальний інференс нейромережі.")