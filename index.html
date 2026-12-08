<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>СМАРТ-АОИ — классификатор плат</title>
<style>
:root{--bg:#0b1220;--panel:#111c30;--line:#273751;--text:#e9f1fb;--muted:#9fb2ca;--cyan:#49d8d0;--red:#ff6b78;--green:#68e0a2}
*{box-sizing:border-box}body{margin:0;background:linear-gradient(135deg,#0b1220,#14253a);font:15px/1.45 system-ui,Arial;color:var(--text)}
header{padding:25px max(18px,calc((100% - 900px)/2));border-bottom:1px solid var(--line)}
.brand{letter-spacing:.18em;color:var(--cyan);font-weight:800;font-size:13px}
h1{font-size:clamp(22px,3.5vw,32px);margin:9px 0}
main{max-width:900px;margin:22px auto;padding:0 16px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:18px;padding:18px;margin-bottom:16px}
label{display:block;color:var(--muted);font-size:13px;margin:12px 0 6px}
input[type=file]{width:100%;background:#0b1425;color:var(--text);border:1px solid var(--line);padding:11px;border-radius:10px}
button{background:var(--cyan);color:#08202a;border:0;border-radius:11px;padding:12px 16px;font-weight:800;cursor:pointer;font:inherit}
button:disabled{opacity:.5;cursor:wait}
.visual{background:#07101d;border:1px dashed #37506f;border-radius:14px;min-height:260px;display:flex;align-items:center;justify-content:center;margin-top:12px;position:relative;overflow:hidden}
.visual img{max-width:100%;max-height:360px;object-fit:contain;display:none}
.placeholder{color:#8196b1;text-align:center;padding:20px}
.status{padding:16px;border-radius:12px;background:#0b1425;border:1px solid var(--line);margin-top:14px;text-align:center}
.status strong{display:block;font-size:22px;margin-bottom:4px}
.status span{font-size:13px;color:var(--muted)}
.verdict-good{color:var(--green);border-color:var(--green)}
.verdict-bad{color:var(--red);border-color:var(--red)}
.verdict-wait{color:var(--muted)}
</style></head>
<body>
<header>
  <div class="brand">СМАРТ-АОИ / КЛАССИФИКАТОР</div>
  <h1>Проверка платы: годна или брак?</h1>
  <p style="color:var(--muted);margin:0">Загрузите фото платы. Модель MobileNetV3 скажет, похожа ли она на годную или дефектную.</p>
</header>
<main>
  <div class="panel">
    <label>1. Загрузите модель (файл .onnx)</label>
    <input id="modelFile" type="file" accept=".onnx">
    <label>2. Загрузите фото платы</label>
    <input id="imageFile" type="file" accept="image/*">
    <div class="visual" id="visual">
      <div class="placeholder" id="placeholder">Здесь появится фото</div>
      <img id="preview" alt="Плата">
    </div>
    <button id="run" disabled style="margin-top:14px">Проверить плату</button>
  </div>

  <div class="panel">
    <h2 style="margin-top:0">Решение системы</h2>
    <div class="status verdict-wait" id="status">
      <strong id="verdict">Ожидание</strong>
      <span id="reason">Загрузите модель и фото, затем нажмите «Проверить».</span>
    </div>
  </div>
</main>
<script src="https://cdn.jsdelivr.net/npm/onnxruntime-web/dist/ort.min.js"></script>
<script>
const $ = id => document.getElementById(id);
let session = null, imgEl = null;

$("modelFile").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  $("verdict").textContent = "Загрузка модели...";
  try {
    const buffer = await file.arrayBuffer();
    session = await ort.InferenceSession.create(buffer);
    $("verdict").textContent = "Модель готова";
    $("reason").textContent = "Теперь загрузите фото платы.";
    updateRunButton();
  } catch (err) {
    $("verdict").textContent = "Ошибка модели";
    $("reason").textContent = err.message;
  }
});

$("imageFile").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;
  const url = URL.createObjectURL(file);
  imgEl = new Image();
  imgEl.onload = () => {
    $("preview").src = url;
    $("preview").style.display = "block";
    $("placeholder").style.display = "none";
    updateRunButton();
  };
  imgEl.src = url;
});

function updateRunButton() {
  $("run").disabled = !(session && imgEl);
}

$("run").addEventListener("click", async () => {
  if (!session || !imgEl) return;
  $("verdict").textContent = "Анализ...";
  $("reason").textContent = "Модель обрабатывает изображение.";
  $("status").className = "status verdict-wait";

  try {
    const canvas = document.createElement("canvas");
    canvas.width = 224; canvas.height = 224;
    const ctx = canvas.getContext("2d");
    ctx.drawImage(imgEl, 0, 0, 224, 224);
    const data = ctx.getImageData(0, 0, 224, 224).data;

    const float32 = new Float32Array(1 * 3 * 224 * 224);
    const mean = [0.485, 0.456, 0.406], std = [0.229, 0.224, 0.225];
    for (let i = 0; i < 224 * 224; i++) {
      float32[i] = (data[i * 4] / 255 - mean[0]) / std[0];
      float32[224 * 224 + i] = (data[i * 4 + 1] / 255 - mean[1]) / std[1];
      float32[2 * 224 * 224 + i] = (data[i * 4 + 2] / 255 - mean[2]) / std[2];
    }

    const tensor = new ort.Tensor("float32", float32, [1, 3, 224, 224]);
    const inputName = session.inputNames[0];
    const results = await session.run({ [inputName]: tensor });
    const output = results[session.outputNames[0]].data;

    const exp = output.map(v => Math.exp(v));
    const sum = exp.reduce((a, b) => a + b, 0);
    const probs = exp.map(v => v / sum);

    const goodProb = probs[0];
    const defectProb = probs[1];
    const isGood = goodProb > defectProb;
    const confidence = Math.max(goodProb, defectProb) * 100;

    if (isGood) {
      $("verdict").textContent = "ГОДНАЯ";
      $("reason").textContent = `Модель уверена на ${confidence.toFixed(1)}%, что плата без дефектов.`;
      $("status").className = "status verdict-good";
    } else {
      $("verdict").textContent = "БРАК";
      $("reason").textContent = `Модель уверена на ${confidence.toFixed(1)}%, что на плате есть дефект.`;
      $("status").className = "status verdict-bad";
    }
  } catch (err) {
    $("verdict").textContent = "Ошибка анализа";
    $("reason").textContent = err.message;
    $("status").className = "status verdict-wait";
  }
});
</script>
</body></html>
