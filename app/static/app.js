// Progressive enhancement for the symptom form. The form still works without
// JavaScript (free-text box + server-side validation).
(function () {
  "use strict";

  // Confidence bars: set widths via CSSOM (allowed by our CSP, unlike inline styles).
  document.querySelectorAll(".bar-fill[data-pct]").forEach(function (el) {
    el.style.width = Math.max(0, Math.min(100, Number(el.dataset.pct))) + "%";
  });

  var form = document.getElementById("symptom-form");
  if (!form) return;

  var search = document.getElementById("symptom-search");
  var addBtn = document.getElementById("add-symptom");
  var chips = document.getElementById("chips");
  var other = document.getElementById("other");
  var errorBox = document.getElementById("client-error");
  var MAX = 20;

  function selected() {
    return Array.prototype.map.call(chips.querySelectorAll("input[name=symptoms]"), function (i) { return i.value; });
  }

  function showError(msg) {
    errorBox.textContent = msg;
    errorBox.hidden = !msg;
  }

  function addChip(raw) {
    var value = (raw || "").trim().toLowerCase().replace(/\s+/g, " ");
    if (!value) return;
    if (selected().indexOf(value) !== -1) { showError(""); return; }
    if (selected().length >= MAX) { showError("You can add at most " + MAX + " symptoms."); return; }

    var li = document.createElement("li");
    li.className = "chip";
    var span = document.createElement("span");
    span.textContent = value; // textContent: never interpret user input as HTML
    var hidden = document.createElement("input");
    hidden.type = "hidden"; hidden.name = "symptoms"; hidden.value = value;
    var rm = document.createElement("button");
    rm.type = "button"; rm.className = "chip-remove"; rm.setAttribute("aria-label", "Remove " + value);
    rm.textContent = "×";
    li.append(span, hidden, rm);
    chips.appendChild(li);
    showError("");
  }

  addBtn.addEventListener("click", function () { addChip(search.value); search.value = ""; search.focus(); });
  search.addEventListener("keydown", function (e) {
    if (e.key === "Enter") { e.preventDefault(); addChip(search.value); search.value = ""; }
  });
  search.addEventListener("change", function () {
    // Selecting an option from the datalist adds it straight away.
    var opts = document.querySelectorAll("#symptom-options option");
    for (var i = 0; i < opts.length; i++) {
      if (opts[i].value === search.value) { addChip(search.value); search.value = ""; break; }
    }
  });
  chips.addEventListener("click", function (e) {
    if (e.target.classList.contains("chip-remove")) e.target.closest(".chip").remove();
  });
  document.querySelectorAll(".tag[data-symptom]").forEach(function (b) {
    b.addEventListener("click", function () { addChip(b.dataset.symptom); });
  });

  form.addEventListener("submit", function (e) {
    if (search.value.trim()) { addChip(search.value); search.value = ""; }
    if (selected().length === 0 && !other.value.trim()) {
      e.preventDefault();
      showError("Please enter at least one symptom.");
      search.focus();
    }
  });
})();
