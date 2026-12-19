// Pure prediction function. Inputs follow the exported feature order.
function classify(x) {
  const parts = x.map((v,i) => (v-model.mean[i])/model.scale[i]*model.weight[i]);
  const logit = parts.reduce((a,b) => a+b, model.bias);
  const p = 1/(1+Math.exp(-logit));
  const outside = model.names.filter((_,i) => x[i]<model.low[i] || x[i]>model.high[i]);
  const review = outside.length>0 || Math.max(p,1-p)<model.cutoff;
  return {p, parts, logit, outside, review, label:p>=0.5 ? "Cammeo" : "Osmancik"};
}

const el = id => document.getElementById(id);
const buttons = [...document.querySelectorAll("[data-example]")];
const names = ["Area","Perimeter","Major axis","Minor axis","Eccentricity","Convex area","Extent"];
const units = ["px²","px","px","px","","px²",""];
const fields = [];
for (const i of [0,5,2,3,1,6,4]) {
  const label = document.createElement("label");
  label.className = "field";
  label.innerHTML = names[i]+'<span><input type="number" step="any" required id="x'+i+
    '" placeholder="Enter value"><small>'+units[i]+'</small></span>';
  el("fields").append(label);
  fields[i] = el("x"+i);
}
function calculate() {
  const a = fields[2].valueAsNumber, b = fields[3].valueAsNumber;
  fields[4].readOnly = el("auto").checked;
  if (el("auto").checked)
    fields[4].value = a>=b && b>0 ? Math.sqrt(1-(b/a)**2).toFixed(8) : "";
}
function resetOutput() {
  el("error").textContent = "";
  el("result").innerHTML = '<p class="tag">AWAITING INPUT</p><h3>New specimen</h3><p class="note">Complete the measurements and classify the grain to see an estimate.</p>';
  el("why").hidden = true;
  buttons.forEach(b => b.setAttribute("aria-pressed","false"));
}
function validate(x) {
  for (const [i,v] of x.entries()) {
    if (!Number.isFinite(v) || v<0 || (i!==4 && v===0)) return "Check the value for "+names[i].toLowerCase()+".";
    if ([0,5].includes(i) && !Number.isSafeInteger(v)) return "Both areas must be whole pixel counts.";
    if (v > 1e9) return "Check the units and image scale.";
  }
  if (x[2] < x[3]) return "The major axis must be at least as long as the minor axis.";
  if (x[5] < x[0]) return "Convex area must be at least as large as grain area.";
  if (x[4]>=1 || x[6]>1) return "Eccentricity must be below 1 and extent at most 1.";
  if (Math.abs(x[4]-Math.sqrt(1-(x[3]/x[2])**2))>0.005)
    return "Eccentricity disagrees with the axes. Check the measurements or use automatic calculation.";
  return "";
}
function pct(p) {
  return (p*100).toFixed(1)+"%";
}
function display() {
  const x = fields.map(f => f.valueAsNumber);
  const message = validate(x);
  if (message) {
    resetOutput();
    el("error").textContent = message;
    return false;
  }
  const {p, parts, logit, outside, review, label} = classify(x);
  const reason = outside.length ? "Outside training range: "+outside.map(n=>names[model.names.indexOf(n)]).join(", ")+". Check the scale."
    : review ? "Neither score reaches the "+pct(model.cutoff)+" routing threshold."
      : "The leading score meets the "+pct(model.cutoff)+" routing threshold.";
  el("error").textContent = "";
  el("result").innerHTML = `<p class="tag">${review?"HOLD FOR INSPECTION":"SUGGESTED VARIETY"}</p>
    <h3 class="${review?"flag":""}">${review?"Manual review":label}</h3>
    <p class="note">${reason}</p><div class="track"><div style="width:${100*p}%"></div></div>
    <div class="row"><span>Cammeo <b>${pct(p)}</b></span><span>Osmancik <b>${pct(1-p)}</b></span></div>`;
  const max = Math.max(...parts.map(Math.abs),1e-12);
  el("why").hidden = false;
  el("why").innerHTML = '<h2>What shaped the score?</h2><p>Each bar shows a change in log-odds. Green points toward Cammeo and amber toward Osmancik.</p>'+
    parts.map((v,i)=>({v,i})).sort((a,b)=>Math.abs(b.v)-Math.abs(a.v)).map(({v,i})=>{
      const width = 50*Math.abs(v)/max;
      return `<div class="impact"><span>${names[i]}</span><div class="axis"><div style="width:${width}%;left:${v<0?50-width:50}%;background:${v<0?"#ce8c28":"#398162"}"></div></div><b>${v>0?"+":""}${v.toFixed(2)}</b></div>`;
    }).join("")+`<p>Intercept ${model.bias.toFixed(2)} &nbsp; · &nbsp; Total log-odds ${logit.toFixed(2)}</p>`;
  return true;
}
function sample(i) {
  el("auto").checked = true;
  fields.forEach((f,j) => f.value = +model.examples[i].values[j].toFixed(6));
  calculate();
  resetOutput();
  buttons[i].setAttribute("aria-pressed","true");
  display();
}
buttons.forEach((b,i) => b.onclick = () => sample(i));
el("form").oninput = () => {calculate(); resetOutput();};
el("form").onsubmit = event => {
  event.preventDefault();
  if (display() && window.innerWidth<=800) el("result").scrollIntoView();
};
el("clear").onclick = () => {
  fields.forEach(f => f.value = "");
  resetOutput();
  fields[0].focus();
};
sample(0);
