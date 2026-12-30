/* @ds-bundle: {"format":4,"namespace":"MC","components":[{"name":"Button"},{"name":"Status"},{"name":"ClassificationBanner"},{"name":"Input"},{"name":"Checkbox"},{"name":"Switch"},{"name":"Tag"},{"name":"Container"},{"name":"NotificationBanner"},{"name":"GlobalStatusBar"},{"name":"Tooltip"},{"name":"Table"},{"name":"Tabs"},{"name":"Select"},{"name":"RadioGroup"},{"name":"Slider"},{"name":"Dialog"},{"name":"Timeline"},{"name":"Log"},{"name":"Tree"},{"name":"SegmentedButton"},{"name":"PopUpMenu"}]} */
(function () {
  "use strict";
  var esc = function (s) { return String(s == null ? "" : s).replace(/[&<>"]/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]; }); };
  /* Status symbol shapes from Astro UXDS (MIT). Shape carries meaning, colour reinforces it. */
  var STATUS = {
    critical: '<path d="M6.00012 10.9558L0.842393 1.5L11.1579 1.5L6.00012 10.9558Z" fill="var(--critical-fill)" stroke="var(--critical-border)"/>',
    serious: '<rect x="1.05029" y="6" width="7.3" height="7.3" transform="rotate(-45 1.05029 6)" fill="var(--serious-fill)" stroke="var(--serious-border)"/>',
    caution: '<rect x="2" y="2" width="8" height="8" fill="var(--caution-fill)" stroke="var(--caution-border)"/>',
    normal: '<circle cx="6" cy="6" r="4" fill="var(--normal-fill)" stroke="var(--normal-border)"/>',
    standby: '<path fill-rule="evenodd" clip-rule="evenodd" d="M6 10C8.209 10 10 8.209 10 6C10 3.791 8.209 2 6 2C3.791 2 2 3.791 2 6C2 8.209 3.791 10 6 10ZM6 8C7.105 8 8 7.105 8 6C8 4.895 7.105 4 6 4C4.895 4 4 4.895 4 6C4 7.105 4.895 8 6 8Z" fill="var(--standby-fill)"/><path d="M10 6C10 8.209 8.209 10 6 10V11C8.761 11 11 8.761 11 6H10ZM6 2C8.209 2 10 3.791 10 6H11C11 3.239 8.761 1 6 1V2ZM2 6C2 3.791 3.791 2 6 2V1C3.239 1 1 3.239 1 6H2ZM6 10C3.791 10 2 8.209 2 6H1C1 8.761 3.239 11 6 11V10ZM7 6C7 6.552 6.552 7 6 7V8C7.105 8 8 7.105 8 6H7ZM6 5C6.552 5 7 5.448 7 6H8C8 4.895 7.105 4 6 4V5ZM5 6C5 5.448 5.448 5 6 5V4C4.895 4 4 4.895 4 6H5ZM6 7C5.448 7 5 6.552 5 6H4C4 7.105 4.895 8 6 8V7Z" fill="var(--standby-border)" fill-opacity="var(--standby-fill-opacity)"/>',
    off: '<circle cx="6" cy="6" r="3" fill="var(--off-fill)" stroke="var(--off-border)"/>'
  };
  var STATUS_LABEL = { critical: "Critical", serious: "Serious", caution: "Caution", normal: "Normal", standby: "Standby", off: "Off" };
  var CLASS_LABEL = { unclassified: "Unclassified", cui: "CUI", confidential: "Confidential", secret: "Secret", topsecret: "Top Secret", topsecretsci: "Top Secret//SCI" };
  var ICON_CLOSE = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M19 6.41 17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg>';

  function Status(o) {
    o = o || {}; var s = STATUS[o.status] ? o.status : "normal";
    var svg = '<span class="mc-status" role="img" aria-label="' + STATUS_LABEL[s] + '"><svg viewBox="0 0 12 12" fill="none" xmlns="http://www.w3.org/2000/svg">' + STATUS[s] + "</svg></span>";
    return o.label ? '<span class="mc-status-row">' + svg + "<span>" + esc(o.label) + "</span></span>" : svg;
  }
  function Button(o) {
    o = o || {}; var cls = ["mc-btn"];
    if (o.variant && o.variant !== "primary") cls.push("mc-btn--" + o.variant);
    if (o.size && o.size !== "medium") cls.push("mc-btn--" + o.size);
    return '<button type="button" class="' + cls.join(" ") + '"' + (o.disabled ? " disabled" : "") + ">" + (o.icon || "") + esc(o.label || "") + "</button>";
  }
  function ClassificationBanner(o) {
    o = o || {}; var c = CLASS_LABEL[o.classification] ? o.classification : "unclassified";
    var tag = o.tag ? " mc-class-tag" : "";
    return '<div class="mc-class mc-class--' + c + tag + '" role="note">' + esc(o.label || CLASS_LABEL[c]) + "</div>";
  }
  var uid = 0;
  function Input(o) {
    o = o || {}; var id = "mc-in-" + (++uid);
    var h = '<div class="mc-field">';
    if (o.label) h += '<label class="mc-label" for="' + id + '">' + esc(o.label) + (o.required ? '<span class="mc-req" aria-hidden="true">*</span>' : "") + "</label>";
    h += '<input class="mc-input" id="' + id + '" type="' + (o.type || "text") + '" placeholder="' + esc(o.placeholder || "") + '" value="' + esc(o.value || "") + '"' + (o.invalid ? ' aria-invalid="true" aria-describedby="' + id + '-e"' : "") + (o.disabled ? " disabled" : "") + (o.required ? " required" : "") + ">";
    if (o.invalid && o.errorText) h += '<div class="mc-error" id="' + id + '-e">' + Status({ status: "critical" }) + "<span>" + esc(o.errorText) + "</span></div>";
    else if (o.helpText) h += '<div class="mc-help">' + esc(o.helpText) + "</div>";
    return h + "</div>";
  }
  function Checkbox(o) {
    o = o || {};
    return '<label class="mc-check"><input type="checkbox"' + (o.checked ? " checked" : "") + (o.disabled ? " disabled" : "") + '><span class="mc-check-box"></span><span>' + esc(o.label || "") + "</span></label>";
  }
  function Switch(o) {
    o = o || {};
    return '<label class="mc-switch"><input type="checkbox" role="switch"' + (o.checked ? " checked" : "") + (o.disabled ? " disabled" : "") + '><span class="mc-switch-track"></span><span>' + esc(o.label || "") + "</span></label>";
  }
  function Tag(o) {
    o = o || {}; var s = ({ pass: 1, fail: 1, unknown: 1 })[o.status] ? o.status : "unknown";
    var t = o.label || ({ pass: "Pass", fail: "Fail", unknown: "Unknown" })[s];
    return '<span class="mc-tag mc-tag--' + s + '">' + esc(t) + "</span>";
  }
  function Container(o) {
    o = o || {};
    return '<section class="mc-container"><header class="mc-container-head">' + (o.status ? Status({ status: o.status }) : "") + "<span>" + esc(o.title || "") + '</span><span class="mc-spacer"></span>' + (o.headerAction || "") + '</header><div class="mc-container-body">' + (o.body || "") + "</div>" + (o.footer ? '<footer class="mc-container-foot">' + o.footer + "</footer>" : "") + "</section>";
  }
  function NotificationBanner(o) {
    o = o || {}; var s = STATUS[o.status] ? o.status : "default";
    return '<div class="mc-banner mc-banner--' + s + '" role="' + (s === "critical" ? "alert" : "status") + '">' + (STATUS[s] ? Status({ status: s }) : "") + '<span class="mc-banner-msg">' + esc(o.message || "") + '</span><button type="button" class="mc-banner-close mc-focus" aria-label="Dismiss">' + ICON_CLOSE + "</button></div>";
  }
  function pad(n, w) { n = String(n); while (n.length < w) n = "0" + n; return n; }
  function clockParts(d) {
    d = d || new Date();
    var start = Date.UTC(d.getUTCFullYear(), 0, 0), doy = Math.floor((d.getTime() - start) / 86400000);
    return { day: pad(doy, 3), time: pad(d.getUTCHours(), 2) + ":" + pad(d.getUTCMinutes(), 2) + ":" + pad(d.getUTCSeconds(), 2) };
  }
  function Clock(o) {
    var p = clockParts(o && o.date);
    return '<div class="mc-clock" aria-label="Day ' + p.day + ", " + p.time + ' UTC"><div class="mc-clock-seg"><span class="mc-clock-val">' + p.day + '</span><span class="mc-clock-lbl">Date</span></div><div class="mc-clock-seg"><span class="mc-clock-val">' + p.time + ' UTC</span><span class="mc-clock-lbl">Time</span></div></div>';
  }
  var ICONS = {
    antenna: '<svg class="ic" viewBox="0 0 32 32" aria-hidden="true"><path d="M6 6a12 12 0 0 0 16.97 16.97L6 6zm9.5 9.5 6-6 1.4 1.4-6 6zM14 22l-3 7h10l-3-7z"/></svg>',
    satellite: '<svg class="ic" viewBox="0 0 32 32" aria-hidden="true"><path d="M13 13l6 6-3 3-6-6zM3 9l5-5 6 6-5 5zM18 24l5-5 6 6-5 5zM21 4h2a7 7 0 0 1 7 7v2h-2v-2a5 5 0 0 0-5-5h-2z"/></svg>',
    processor: '<svg class="ic" viewBox="0 0 32 32" aria-hidden="true"><path d="M9 9h14v14H9zM12 4h2v4h-2zm6 0h2v4h-2zM12 24h2v4h-2zm6 0h2v4h-2zM4 12h4v2H4zm0 6h4v2H4zm20-6h4v2h-4zm0 6h4v2h-4z"/></svg>'
  };
  function MonitoringIcon(o) {
    return '<div class="mc-micon"><div class="mc-micon-g">' + (ICONS[o.icon] || ICONS.antenna) + Status({ status: o.status }) + "</div><span>" + esc(o.label) + "</span></div>";
  }
  function GlobalStatusBar(o) {
    o = o || {};
    var icons = (o.monitors || []).map(MonitoringIcon).join("");
    return '<header class="mc-gsb"><div class="mc-gsb-app"><span class="mc-gsb-domain">' + esc(o.domain || "") + '</span><span class="mc-gsb-name"><b>' + esc(o.appName || "") + "</b> " + esc(o.appState || "") + "</span></div>" + Clock({ date: o.date }) + '<span class="mc-gsb-spacer"></span><div class="mc-micons">' + icons + "</div>" + (o.action || "") + "</header>";
  }
  function Tooltip(o) { return '<span class="mc-tooltip" role="tooltip">' + esc((o || {}).message || "") + "</span>"; }


  var CARET = '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M7 10l5 5 5-5z"/></svg>';
  var TCARET = '<svg class="mc-tree-caret" viewBox="5 5 14 14" aria-hidden="true"><path d="M7 10l5 5 5-5z"/></svg>';
  function cell(v) { return v && typeof v === "object" && v.status ? Status({ status: v.status, label: v.label }) : esc(v); }
  function Table(o) {
    o = o || {}; var cols = o.columns || [];
    var h = '<table class="mc-table"><thead><tr>' + cols.map(function (c) { return '<th scope="col"' + (c.numeric ? ' class="mc-num"' : "") + ">" + esc(c.label) + "</th>"; }).join("") + "</tr></thead><tbody>";
    (o.rows || []).forEach(function (r, i) {
      h += "<tr" + (o.selected === i ? ' aria-selected="true"' : "") + ">" + cols.map(function (c) { return "<td" + (c.numeric ? ' class="mc-num"' : "") + ">" + cell(r[c.key]) + "</td>"; }).join("") + "</tr>";
    });
    return h + "</tbody></table>";
  }
  function Tabs(o) {
    o = o || {}; var id = "mc-tabs-" + (++uid), sel = o.selected || 0, tabs = o.tabs || [];
    var h = '<div class="mc-tabset" data-mc-tabs><div class="mc-tabs" role="tablist">';
    tabs.forEach(function (t, i) { h += '<button type="button" class="mc-tab" role="tab" id="' + id + "-t" + i + '" aria-controls="' + id + "-p" + i + '" aria-selected="' + (i === sel) + '" tabindex="' + (i === sel ? 0 : -1) + '"' + (t.disabled ? " disabled" : "") + ">" + esc(t.label) + "</button>"; });
    h += "</div>";
    tabs.forEach(function (t, i) { h += '<div class="mc-tab-panel" role="tabpanel" id="' + id + "-p" + i + '" aria-labelledby="' + id + "-t" + i + '"' + (i === sel ? "" : " hidden") + ">" + (t.content || "") + "</div>"; });
    return h + "</div>";
  }
  function Select(o) {
    o = o || {}; var id = "mc-sel-" + (++uid);
    var h = '<div class="mc-field">' + (o.label ? '<label class="mc-label" for="' + id + '">' + esc(o.label) + "</label>" : "") + '<span class="mc-select-wrap"><select class="mc-select" id="' + id + '"' + (o.invalid ? ' aria-invalid="true"' : "") + (o.disabled ? " disabled" : "") + ">";
    if (o.placeholder) h += '<option value="" disabled' + (o.value == null ? " selected" : "") + ">" + esc(o.placeholder) + "</option>";
    (o.options || []).forEach(function (op) { var v = typeof op === "string" ? op : op.value, l = typeof op === "string" ? op : op.label; h += '<option value="' + esc(v) + '"' + (o.value === v ? " selected" : "") + ">" + esc(l) + "</option>"; });
    h += '</select><span class="mc-select-caret">' + CARET + "</span></span>";
    if (o.helpText) h += '<div class="mc-help">' + esc(o.helpText) + "</div>";
    return h + "</div>";
  }
  function RadioGroup(o) {
    o = o || {}; var name = o.name || "mc-radio-" + (++uid);
    return '<fieldset class="mc-radio-group">' + (o.label ? "<legend>" + esc(o.label) + "</legend>" : "") + (o.options || []).map(function (op) {
      var v = typeof op === "string" ? op : op.value, l = typeof op === "string" ? op : op.label, dis = typeof op === "object" && op.disabled;
      return '<label class="mc-radio"><input type="radio" name="' + esc(name) + '" value="' + esc(v) + '"' + (o.value === v ? " checked" : "") + (dis || o.disabled ? " disabled" : "") + '><span class="mc-radio-dot"></span><span>' + esc(l) + "</span></label>";
    }).join("") + "</fieldset>";
  }
  function Slider(o) {
    o = o || {}; var id = "mc-sl-" + (++uid), min = o.min != null ? o.min : 0, max = o.max != null ? o.max : 100, val = o.value != null ? o.value : min, step = o.step || 1;
    var pct = ((val - min) / (max - min)) * 100;
    var h = '<div class="mc-slider" data-mc-slider><label class="mc-slider-label" for="' + id + '"><span>' + esc(o.label || "") + '</span><output for="' + id + '">' + esc(val) + esc(o.unit || "") + '</output></label><input class="mc-range" type="range" id="' + id + '" min="' + min + '" max="' + max + '" step="' + step + '" value="' + val + '" data-unit="' + esc(o.unit || "") + '" style="--pct:' + pct + '%"' + (o.disabled ? " disabled" : "") + ">";
    if (o.axisLabels) h += '<div class="mc-slider-axis">' + o.axisLabels.map(function (a) { return "<span>" + esc(a) + "</span>"; }).join("") + "</div>";
    return h + "</div>";
  }
  function Dialog(o) {
    o = o || {}; var id = "mc-dlg-" + (++uid);
    return '<div class="mc-dialog" role="dialog" aria-modal="true" aria-labelledby="' + id + '"><div class="mc-dialog-head" id="' + id + '">' + (o.status ? Status({ status: o.status }) : "") + "<span>" + esc(o.title || "") + '</span></div><div class="mc-dialog-body">' + esc(o.message || "") + '</div><div class="mc-dialog-foot">' + (o.denyLabel ? Button({ label: o.denyLabel, variant: "secondary" }) : "") + Button({ label: o.confirmLabel || "Confirm" }) + "</div></div>";
  }
  function Timeline(o) {
    o = o || {}; var s = o.start, e = o.end, span = e - s, ticks = o.ticks || [];
    var pos = function (t) { return ((t - s) / span * 100).toFixed(3) + "%"; };
    var h = '<div class="mc-timeline"><div class="mc-tl-corner"></div><div class="mc-tl-ruler">' + ticks.map(function (t) { return "<span>" + esc(t) + "</span>"; }).join("") + "</div>";
    (o.tracks || []).forEach(function (tr) {
      h += '<div class="mc-tl-label">' + (tr.status ? Status({ status: tr.status }) : "") + "<span>" + esc(tr.label) + '</span></div><div class="mc-tl-track">';
      (tr.events || []).forEach(function (ev) { h += '<div class="mc-tl-event" style="left:' + pos(ev.start) + ";width:" + ((ev.end - ev.start) / span * 100).toFixed(3) + '%" title="' + esc(ev.label) + '">' + (ev.status ? Status({ status: ev.status }) : "") + "<span>" + esc(ev.label) + "</span></div>"; });
      if (o.playhead != null) h += '<div class="mc-tl-playhead" style="left:' + pos(o.playhead) + '"></div>';
      h += "</div>";
    });
    return h + "</div>";
  }
  function Log(o) {
    o = o || {};
    return '<section class="mc-log"><div class="mc-log-head">' + esc(o.title || "Event log") + "<span>" + (o.entries || []).length + ' events</span></div><ol role="log">' + (o.entries || []).map(function (en) { return "<li><time>" + esc(en.time) + "</time>" + Status({ status: en.status || "normal" }) + "<span>" + esc(en.message) + "</span></li>"; }).join("") + "</ol></section>";
  }
  function treeNodes(nodes, lvl, sel) {
    return nodes.map(function (n) {
      var kids = n.children && n.children.length;
      return '<li class="mc-tree-item" role="treeitem"' + (kids ? ' aria-expanded="' + (n.expanded !== false) + '"' : "") + '><div class="mc-tree-row" tabindex="-1" style="--lvl:' + lvl + '"' + (n.id && n.id === sel ? ' aria-selected="true"' : "") + ">" + (kids ? TCARET : '<span class="mc-tree-leafpad"></span>') + (n.status ? Status({ status: n.status }) : "") + "<span>" + esc(n.label) + "</span></div>" + (kids ? '<ul role="group">' + treeNodes(n.children, lvl + 1, sel) + "</ul>" : "") + "</li>";
    }).join("");
  }
  function Tree(o) { o = o || {}; return '<ul class="mc-tree" role="tree" data-mc-tree aria-label="' + esc(o.label || "Tree") + '">' + treeNodes(o.nodes || [], 0, o.selected) + "</ul>"; }
  function SegmentedButton(o) {
    o = o || {}; var sel = o.selected || 0;
    return '<div class="mc-seg" role="group" data-mc-seg' + (o.label ? ' aria-label="' + esc(o.label) + '"' : "") + ">" + (o.segments || []).map(function (s, i) { return '<button type="button" aria-pressed="' + (i === sel) + '">' + esc(s) + "</button>"; }).join("") + "</div>";
  }
  function PopUpMenu(o) {
    o = o || {};
    return '<ul class="mc-menu" role="menu">' + (o.items || []).map(function (it) {
      if (it === "-" || it.divider) return '<li class="mc-menu-sep" role="separator"></li>';
      return '<li class="mc-menu-item" role="menuitem" tabindex="-1"' + (it.disabled ? ' aria-disabled="true"' : "") + ">" + (it.status ? Status({ status: it.status }) : "") + "<span>" + esc(it.label) + "</span>" + (it.shortcut ? "<kbd>" + esc(it.shortcut) + "</kbd>" : "") + "</li>";
    }).join("") + "</ul>";
  }
  /* Wire the interactive behaviours (tabs, tree, segmented button, slider readout) inside root. */
  function enhance(root) {
    root = root || document;
    if (root.__mcEnhanced) return; root.__mcEnhanced = true;
    root.addEventListener("click", function (ev) {
      var t = ev.target.closest ? ev.target : null; if (!t) return;
      var tab = t.closest(".mc-tab");
      if (tab && !tab.disabled) {
        var set = tab.closest("[data-mc-tabs]");
        set.querySelectorAll(".mc-tab").forEach(function (b) { var on = b === tab; b.setAttribute("aria-selected", on); b.tabIndex = on ? 0 : -1; var p = set.querySelector("#" + b.getAttribute("aria-controls")); if (p) p.hidden = !on; });
        return;
      }
      var seg = t.closest("[data-mc-seg] button");
      if (seg) { seg.parentNode.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", b === seg); }); return; }
      var row = t.closest(".mc-tree-row");
      if (row) {
        var item = row.parentNode, tree = row.closest("[data-mc-tree]");
        if (item.hasAttribute("aria-expanded") && t.closest(".mc-tree-caret")) { item.setAttribute("aria-expanded", item.getAttribute("aria-expanded") !== "true"); return; }
        tree.querySelectorAll(".mc-tree-row[aria-selected]").forEach(function (r) { r.removeAttribute("aria-selected"); });
        row.setAttribute("aria-selected", "true");
      }
    });
    root.addEventListener("input", function (ev) {
      var r = ev.target; if (!r.classList || !r.classList.contains("mc-range")) return;
      var pct = ((r.value - r.min) / (r.max - r.min)) * 100; r.style.setProperty("--pct", pct + "%");
      var out = r.parentNode.querySelector("output"); if (out) out.textContent = r.value + (r.getAttribute("data-unit") || "");
    });
  }
  /* Fill any element carrying data-mc="<Component>" and data-* props (JSON in data-props). */
  function render(root) {
    root = root || document;
    var els = root.querySelectorAll("[data-mc]");
    for (var i = 0; i < els.length; i++) {
      var el = els[i], fn = api[el.getAttribute("data-mc")];
      if (typeof fn !== "function") continue;
      var props = {}; try { props = JSON.parse(el.getAttribute("data-props") || "{}"); } catch (e) {}
      el.outerHTML = fn(props);
    }
  }
  var api = { Button: Button, Status: Status, ClassificationBanner: ClassificationBanner, Input: Input, Checkbox: Checkbox, Switch: Switch, Tag: Tag, Container: Container, NotificationBanner: NotificationBanner, GlobalStatusBar: GlobalStatusBar, Clock: Clock, MonitoringIcon: MonitoringIcon, Tooltip: Tooltip, Table: Table, Tabs: Tabs, Select: Select, RadioGroup: RadioGroup, Slider: Slider, Dialog: Dialog, Timeline: Timeline, Log: Log, Tree: Tree, SegmentedButton: SegmentedButton, PopUpMenu: PopUpMenu, enhance: enhance, render: render, statuses: ["critical", "serious", "caution", "normal", "standby", "off"], classifications: Object.keys(CLASS_LABEL) };
  window.MC = Object.assign(window.MC || {}, api);
})();
