"use strict";

const people = [...document.querySelectorAll("#people li")];
const ranking = document.querySelector("#ranking");
const swap = document.querySelector("#swap");
const decision = document.querySelector("#decision");
const figure = document.querySelector("#framework");
const trace = document.querySelector("#trace");
const traceSwap = document.querySelector("#trace-swap");
const nameOf = person => person.querySelector("strong").textContent;

// Evaluate each rule once for the August request. A prohibition can match too.
const month = document.querySelector("#month").textContent;
const active = people.filter(person => person.dataset.month === month);
for (const person of people) {
  const matches = active.includes(person);
  person.classList.toggle("applies", matches);
  person.querySelector("span").textContent = matches ? "Applies" : "No match";
}

function annotate(node, text) {
  const tag = node.querySelector(".case-value") ?? document.createElement("span");
  tag.className = "case-value";
  tag.textContent = text;
  node.append(tag);
}

// The active set and its local judgments stay fixed when the priority changes.
for (const state of figure.querySelectorAll("[data-local]")) {
  const group = people.filter(person =>
    (active.includes(person) ? person.dataset.decision : "empty") === state.dataset.local
  );
  if (group.length) annotate(state, group.map(nameOf).join(", "));
}
annotate(figure.querySelector(".active-set"), "{" + active.map(nameOf).join(", ") + "}");
const polarities = new Set(active.map(person => person.dataset.decision));
const collective = ["empty", "agree", "disagree"][polarities.size];
figure.querySelector(`[data-group="${collective}"]`).classList.add("observed");

function resolveExample() {
  const order = [...ranking.children];
  const principals = order.map(item => document.getElementById(item.dataset.person));
  const ordered = principals.filter(person => active.includes(person));
  const [governing, other] = ordered;
  order.forEach((item, index) => {
    const person = principals[index];
    const excluded = !active.includes(person);
    item.classList.toggle("excluded", excluded);
    item.classList.toggle("governing", person === governing);
    item.querySelector("small").textContent = excluded ? "Inactive"
      : person === governing ? "Highest active" : "Lower priority";
  });

  const label = governing.dataset.decision;
  const permitted = label === "Permitted";
  decision.dataset.decision = label;
  decision.querySelector("img").src = governing.querySelector("img").src;
  decision.querySelector(".portrait span").textContent = permitted ? "✓" : "×";
  decision.querySelector("strong").textContent = label;
  decision.querySelector("p").textContent =
    `${nameOf(governing)} outranks ${nameOf(other)}.`;
  annotate(figure.querySelector("#selection"), ordered.map(nameOf).join(" ≻ "));
  annotate(figure.querySelector("#resolution"), nameOf(governing) + " → " + (permitted ? "Permit" : "Prohibit"));
}

function swapPriorities() {
  const reversed = swap.getAttribute("aria-pressed") !== "true";
  swap.setAttribute("aria-pressed", String(reversed));
  traceSwap.setAttribute("aria-pressed", String(reversed));
  ranking.append(ranking.children[1]);
  resolveExample();
}
swap.addEventListener("click", swapPriorities);
traceSwap.addEventListener("click", swapPriorities);

function toggleTrace() {
  figure.classList.toggle("tracing", trace.checked);
  traceSwap.disabled = !trace.checked;
}
trace.addEventListener("change", toggleTrace);
figure.querySelector(".trace-bar").hidden = false;
resolveExample();

swap.disabled = false;
toggleTrace();

// Honor existing bookmarks as well as links into the collapsed derivation.
function revealSection() {
  if (location.hash === "#results") {
    location.replace("#evaluation");
    return;
  }
  const target = document.getElementById(location.hash.slice(1));
  const derivation = document.querySelector("#derivation");
  if (derivation.contains(target)) {
    derivation.open = true;
    target.scrollIntoView();
  }
}
window.addEventListener("hashchange", revealSection);
revealSection();
