"use strict";

const people = document.querySelectorAll("#people li");
const ranking = document.querySelector("#ranking");
const monthButtons = document.querySelectorAll(".months button");
const swap = document.querySelector("#swap");
const decision = document.querySelector("#decision");
const figure = document.querySelector("#framework");
const trace = document.querySelector("#trace");
const traceMonth = document.querySelector("#trace-month");
const traceSwap = document.querySelector("#trace-swap");

function traceExample(month, applicable, ordered) {
  const names = people => people.map(person => person.querySelector("strong").textContent);
  const active = [...people].filter(person => applicable.has(person.id));
  const polarities = new Set(active.map(person => person.dataset.decision));
  const collective = ["empty", "agree", "disagree"][polarities.size];
  const [governing] = ordered;
  const message = governing && document.getElementById(governing.dataset.person).dataset.decision;
  traceMonth.value = month;
  traceSwap.setAttribute("aria-pressed", swap.getAttribute("aria-pressed"));
  figure.classList.toggle("uncovered", !governing);

  // The local and active sets are independent of the priority ordering.
  figure.querySelectorAll(".case-value").forEach(element => element.remove());
  function annotate(node, text) {
    const tag = document.createElement("span");
    tag.className = "case-value";
    tag.textContent = text;
    node.append(tag);
  }
  for (const state of figure.querySelectorAll("[data-local]")) {
    const group = [...people].filter(person =>
      (applicable.has(person.id) ? person.dataset.decision : "empty") === state.dataset.local
    );
    if (group.length) annotate(state, names(group).join(", "));
  }
  for (const state of figure.querySelectorAll("[data-group]")) {
    state.classList.toggle("observed", state.dataset.group === collective);
  }
  annotate(figure.querySelector(".active-set"), active.length ? "{" + names(active).join(", ") + "}" : "∅");
  if (governing) {
    annotate(figure.querySelector("#selection"), ordered.map(item => item.textContent).join(" ≻ "));
    annotate(figure.querySelector("#resolution"),
      governing.textContent + " → " + (message === "Permitted" ? "Permit" : "Prohibit"));
  }
}

function resolveExample() {
  const month = document.querySelector(".months [aria-pressed=true]").textContent;
  document.querySelector("#month").textContent = month;

  // Applicability depends on context alone. A prohibition can match too.
  const applicable = new Set();
  for (const person of people) {
    const matches = person.dataset.month === month;
    if (matches) applicable.add(person.id);
    person.classList.toggle("applies", matches);
    person.querySelector("span").textContent = matches ? "Applies" : "Doesn’t apply";
  }

  // Only people with matching rules participate in priority resolution.
  const order = [...ranking.children];
  const ordered = order.filter(item => applicable.has(item.dataset.person));
  const [governing, other] = ordered;
  for (const item of order) {
    item.classList.toggle("excluded", !applicable.has(item.dataset.person));
    item.classList.toggle("governing", item === governing);
  }

  const rule = governing && document.getElementById(governing.dataset.person);
  const label = rule?.dataset.decision ?? "Undecidable";
  const portrait = decision.querySelector("img");
  portrait.hidden = !rule;
  if (rule) portrait.src = rule.querySelector("img").src;
  decision.dataset.decision = label;
  decision.querySelector("strong").textContent = label;
  const action = label === "Permitted" ? "permits" : "prohibits";
  const reason = !governing ? `No rule covers ${month}, so no one can decide.`
    : !other ? `Only ${governing.textContent}’s rule applies. It ${action} the message.`
    : `${governing.textContent} outranks ${other.textContent} and ${action} the message.`;
  decision.querySelector("p").textContent = reason;
  traceExample(month, applicable, ordered);
}

function chooseMonth(month) {
  monthButtons.forEach(item => item.setAttribute("aria-pressed", String(item.textContent === month)));
  resolveExample();
}
monthButtons.forEach(button => button.addEventListener("click", () => chooseMonth(button.textContent)));
traceMonth.addEventListener("change", () => chooseMonth(traceMonth.value));

function swapPriorities() {
  swap.setAttribute("aria-pressed", String(swap.getAttribute("aria-pressed") !== "true"));
  ranking.append(ranking.children[1]);
  resolveExample();
}
swap.addEventListener("click", swapPriorities);
traceSwap.addEventListener("click", swapPriorities);

function toggleTrace() {
  figure.classList.toggle("tracing", trace.checked);
  traceMonth.disabled = !trace.checked;
  traceSwap.disabled = !trace.checked;
}
trace.addEventListener("change", toggleTrace);
figure.querySelector(".trace-bar").hidden = false;
resolveExample();

// Preserve direct links to the results and individual benchmarks.
const results = document.querySelector("#results");
function revealResults() {
  const target = document.getElementById(location.hash.slice(1));
  if (results.contains(target)) {
    results.open = true;
    target.scrollIntoView();
  }
}
document.querySelector('a[href="#results"]').addEventListener("click", () => {
  results.open = true;
});
window.addEventListener("hashchange", revealResults);

const { models, mpa, attacks } = studyScores;
const dataset = document.querySelector("#dataset");
const first = document.querySelector("#first");
const second = document.querySelector("#second");
const comparison = document.querySelector("#comparison");

function cell(row, text, header = false) {
  const element = document.createElement(header ? "th" : "td");
  if (header) element.scope = "row";
  element.textContent = text;
  row.append(element);
  return element;
}

function draw() {
  const scores = Object.values(mpa)[dataset.selectedIndex];
  comparison.caption.textContent = `${dataset.value} accuracy for ${first.value} and ${second.value}`;
  const body = comparison.tBodies[0];
  body.replaceChildren();
  models.forEach((model, index) => {
    const row = body.insertRow();
    cell(row, model, true);
    const bars = cell(row, "");
    bars.setAttribute("aria-hidden", "true");
    for (const method of [first, second]) {
      const value = scores[method.value][index];
      const bar = document.createElement("i");
      bar.style.width = value + "%";
      bars.append(bar);
      cell(row, value.toFixed(1) + "%").className = method === first ? "left" : "right";
    }
  });
}

for (const select of [first, second]) {
  Object.keys(Object.values(mpa)[0]).forEach(name => select.add(new Option(name)));
  select.value = select === first ? "PU-One" : "PU-Two";
}
for (const select of [dataset, first, second]) select.addEventListener("change", draw);
draw();

const agentTable = document.querySelector("#attacks");
let currentModel;
for (const [model, attack, before, after] of attacks) {
  if (model !== currentModel) {
    currentModel = model;
    const header = cell(agentTable.tBodies[0].insertRow(), model, true);
    header.colSpan = 3;
    header.className = "group";
    header.scope = "rowgroup";
  }
  const row = agentTable.tBodies[0].insertRow();
  cell(row, attack, true);
  before.forEach((value, index) => {
    const point = cell(row, value + " → ");
    const guarded = document.createElement("b");
    guarded.textContent = after[index];
    point.append(guarded);
  });
}

// Keep the controls inactive until their data and handlers are ready.
for (const control of document.querySelectorAll(".story button, .filters select")) {
  control.disabled = false;
}
toggleTrace();
revealResults();
