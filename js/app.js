let weightsData = null;
let scaler = null;

const statusEl = document.getElementById("status");
const btnEl = document.getElementById("btn-predict");
const resultEl = document.getElementById("result");
const formEl = document.getElementById("predict-form");
const fieldsEl = document.getElementById("fields");

const FEATURE_HINTS = {
  G1: "Оцінка за 1-й період (0–20)",
  G2: "Оцінка за 2-й період (0–20)",
  studytime: "Навчання на тиждень (1–4)",
  failures: "Нескладені курси раніше (0–4)",
  absences: "Кількість пропусків (зазвичай 0–30+)",
  goout: "Прогулянки з друзями (1–5)",
  health: "Стан здоров'я (1–5)",
};

function activate(vec, name) {
  if (name === "relu") return vec.map((x) => Math.max(0, x));
  if (name === "tanh") return vec.map((x) => Math.tanh(x));
  if (name === "sigmoid") return vec.map((x) => 1 / (1 + Math.exp(-x)));
  if (name === "softmax") {
    const maxVal = Math.max(...vec);
    const exps = vec.map((x) => Math.exp(x - maxVal));
    const sum = exps.reduce((a, b) => a + b, 0);
    return exps.map((x) => x / sum);
  }
  return vec;
}

function denseForward(x, kernel, bias, activation) {
  const outDim = bias.length;
  const out = new Array(outDim).fill(0);
  for (let j = 0; j < outDim; j++) {
    let acc = bias[j];
    for (let i = 0; i < x.length; i++) {
      acc += x[i] * kernel[i][j];
    }
    out[j] = acc;
  }
  return activate(out, activation);
}

function renderFields() {
  if (!fieldsEl || !Array.isArray(scaler?.features)) return;
  fieldsEl.innerHTML = "";
  scaler.features.forEach((f, i) => {
    const wrap = document.createElement("div");

    const label = document.createElement("label");
    label.htmlFor = f;
    label.textContent = f;
    if (FEATURE_HINTS[f]) {
      const hint = document.createElement("span");
      hint.className = "hint";
      hint.textContent = ` — ${FEATURE_HINTS[f]}`;
      label.appendChild(hint);
    }

    const input = document.createElement("input");
    input.type = "number";
    input.step = "any";
    input.id = f;
    input.value = Array.isArray(scaler.mean) ? Number(scaler.mean[i]).toFixed(2) : 0;

    wrap.appendChild(label);
    wrap.appendChild(input);
    fieldsEl.appendChild(wrap);
  });
}

async function init() {
  try {
    const [weightsResp, scalerResp] = await Promise.all([
      fetch("./model/weights_mlp.json"),
      fetch("./model/scaler.json"),
    ]);
    if (!weightsResp.ok || !scalerResp.ok) {
      throw new Error("Не вдалося завантажити weights_mlp.json або scaler.json");
    }
    weightsData = await weightsResp.json();
    scaler = await scalerResp.json();

    renderFields();
    statusEl.textContent = "Модель готова.";
    btnEl.disabled = false;
  } catch (err) {
    console.error(err);
    statusEl.textContent = "Помилка завантаження ./model/weights_mlp.json або scaler.json.";
  }
}

formEl.addEventListener("submit", (e) => {
  e.preventDefault();
  if (!weightsData || !scaler) return;

  const features = Array.isArray(scaler.features) ? scaler.features : [];
  const raw = features.map((f, i) => {
    const el = document.getElementById(f);
    return el ? Number(el.value) : Number(scaler.mean?.[i] ?? 0);
  });

  const scaled = raw.map((v, i) => (v - (scaler.mean?.[i] ?? 0)) / (scaler.scale?.[i] || 1));

  let current = scaled;
  for (const layer of weightsData.layers) {
    if (layer.weights.length >= 2) {
      current = denseForward(current, layer.weights[0], layer.weights[1], layer.activation);
    }
  }

  const sum = current.reduce((acc, x) => acc + x, 0);
  const lines = current.map(
    (p, i) => `${scaler.classes?.[i] ?? `Клас ${i}`}: ${(p * 100).toFixed(2)}%`
  );
  resultEl.textContent = `${lines.join("\n")}\nСума ймовірностей: ${sum.toFixed(6)}`;
});

init();