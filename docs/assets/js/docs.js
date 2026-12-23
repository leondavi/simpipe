/* simpipe guides: search, sidebar drawer and table-of-contents highlighting.
   Theme toggle, top menu and copy buttons come from site.js.
   Pages stay fully readable without JavaScript. */
(function () {
  "use strict";

  /* ---------------------------------------------------------------- sidebar drawer */
  function initSidebar() {
    var side = document.getElementById("docs-sidebar");
    var toggle = document.querySelector("[data-sidebar-toggle]");
    var scrim = document.querySelector(".docs-scrim");
    if (!side || !toggle) return;
    function setOpen(open) {
      side.classList.toggle("is-open", open);
      toggle.setAttribute("aria-expanded", String(open));
      if (scrim) scrim.hidden = !open;
      document.body.style.overflow = open ? "hidden" : "";
      if (open) {
        var cur = side.querySelector('[aria-current="page"]') || side.querySelector("a");
        if (cur) cur.focus();
      } else {
        toggle.focus();
      }
    }
    toggle.addEventListener("click", function () { setOpen(!side.classList.contains("is-open")); });
    document.querySelectorAll("[data-sidebar-close]").forEach(function (b) {
      b.addEventListener("click", function () { setOpen(false); });
    });
    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape" && side.classList.contains("is-open")) setOpen(false);
    });
    // keep the current page visible in a long sidebar
    var cur = side.querySelector('[aria-current="page"]');
    if (cur && cur.scrollIntoView && window.innerWidth > 960) {
      var r = cur.getBoundingClientRect();
      if (r.bottom > window.innerHeight - 40) side.scrollTop = cur.offsetTop - 120;
    }
  }

  /* ---------------------------------------------------------------- toc scrollspy */
  function initToc() {
    var links = Array.prototype.slice.call(document.querySelectorAll(".docs-toc .toc a"));
    if (!links.length || !("IntersectionObserver" in window)) return;
    var map = {};
    links.forEach(function (a) { map[decodeURIComponent(a.getAttribute("href").slice(1))] = a; });
    var heads = Object.keys(map).map(function (id) { return document.getElementById(id); }).filter(Boolean);
    var visible = {};
    function update() {
      var best = null;
      for (var i = 0; i < heads.length; i++) {
        if (visible[heads[i].id]) { best = heads[i].id; break; }
      }
      if (!best) {
        // nothing in the band: pick the last heading above the viewport
        for (var j = heads.length - 1; j >= 0; j--) {
          if (heads[j].getBoundingClientRect().top < 120) { best = heads[j].id; break; }
        }
      }
      links.forEach(function (a) { a.classList.remove("is-active"); a.removeAttribute("aria-current"); });
      if (best && map[best]) { map[best].classList.add("is-active"); map[best].setAttribute("aria-current", "location"); }
    }
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) { visible[en.target.id] = en.isIntersecting; });
      update();
    }, { rootMargin: "-70px 0px -65% 0px" });
    heads.forEach(function (h) { io.observe(h); });
    window.addEventListener("scroll", function () { if (!Object.keys(visible).some(function (k) { return visible[k]; })) update(); }, { passive: true });
  }

  /* ---------------------------------------------------------------- search */
  var index = null, loading = null;
  function loadIndex() {
    if (index) return Promise.resolve(index);
    if (loading) return loading;
    loading = fetch("search-index.json").then(function (r) {
      if (!r.ok) throw new Error(r.status);
      return r.json();
    }).then(function (data) {
      index = data.map(function (e) {
        e._p = (e.p || "").toLowerCase(); e._h = (e.h || "").toLowerCase();
        e._k = (e.k || "").toLowerCase(); e._x = (e.x || "").toLowerCase();
        return e;
      });
      return index;
    });
    return loading;
  }
  function escapeHtml(s) {
    return s.replace(/[&<>"']/g, function (c) { return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]; });
  }
  function terms(q) { return q.toLowerCase().split(/\s+/).filter(function (t) { return t.length > 0; }); }
  function score(e, ts) {
    var s = 0;
    for (var i = 0; i < ts.length; i++) {
      var t = ts[i], hit = 0;
      if (e._h.indexOf(t) >= 0) hit += e._h.indexOf(t) === 0 ? 14 : 10;
      if (e._p.indexOf(t) >= 0) hit += 6;
      if (e._k.indexOf(t) >= 0) hit += 4;
      var x = e._x.indexOf(t);
      if (x >= 0) { hit += 2; if (e._x.indexOf(t, x + t.length) >= 0) hit += 1; }
      if (!hit) return 0; // every term must match somewhere
      s += hit;
    }
    if (!e.h) s -= 1; // prefer sections over page intros when tied
    return s;
  }
  function snippet(e, ts) {
    var text = e.x || "", low = e._x, pos = -1;
    for (var i = 0; i < ts.length && pos < 0; i++) pos = low.indexOf(ts[i]);
    var start = Math.max(0, pos - 60);
    var s = (start > 0 ? "\u2026" : "") + text.slice(start, start + 180) + (text.length > start + 180 ? "\u2026" : "");
    return highlightTerms(s, ts);
  }
  function highlightTerms(s, ts) {
    var out = escapeHtml(s);
    ts.forEach(function (t) {
      if (t.length < 2) return;
      var re = new RegExp("(" + t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&") + ")", "ig");
      out = out.replace(re, "<mark>$1</mark>");
    });
    return out;
  }

  function initSearch() {
    var root = document.querySelector("[data-search]");
    if (!root) return;
    var input = root.querySelector("input");
    var panel = root.querySelector(".search__panel");
    var active = -1, items = [];

    function close() {
      panel.hidden = true; input.setAttribute("aria-expanded", "false"); input.removeAttribute("aria-activedescendant"); active = -1;
    }
    function setActive(i) {
      items.forEach(function (it, k) { it.setAttribute("aria-selected", String(k === i)); });
      active = i;
      if (items[i]) { input.setAttribute("aria-activedescendant", items[i].id); items[i].scrollIntoView({ block: "nearest" }); }
    }
    function render(q) {
      var ts = terms(q);
      if (!ts.length) { close(); return; }
      var res = index.map(function (e) { return { e: e, s: score(e, ts) }; })
        .filter(function (r) { return r.s > 0; })
        .sort(function (a, b) { return b.s - a.s; })
        .slice(0, 9);
      if (!res.length) {
        panel.innerHTML = '<p class="search__empty">No results for <strong>' + escapeHtml(q) + "</strong>. Try a parameter name such as <code>rob_size</code> or a topic such as <em>occupancy</em>.</p>";
        items = [];
      } else {
        panel.innerHTML = res.map(function (r, k) {
          var e = r.e;
          var title = e.h ? highlightTerms(e.h, ts) : highlightTerms(e.p, ts);
          var path = escapeHtml(e.s + " / " + e.p + (e.k ? " / " + e.k : ""));
          return '<a class="search__item" role="option" id="sr-' + k + '" aria-selected="false" href="' + e.u + '">' +
            '<span class="search__item-path">' + path + '</span><span class="search__item-title">' + title + "</span>" +
            '<span class="search__item-text">' + snippet(e, ts) + "</span></a>";
        }).join("");
        items = Array.prototype.slice.call(panel.querySelectorAll(".search__item"));
      }
      panel.hidden = false; input.setAttribute("aria-expanded", "true"); active = -1;
    }
    function run() {
      var q = input.value.trim();
      if (!q) { close(); return; }
      loadIndex().then(function () { render(q); }, function () {
        panel.innerHTML = '<p class="search__empty">Search needs the page to be served over HTTP (for example <code>python3 -m http.server</code> in <code>docs/</code>).</p>';
        panel.hidden = false;
      });
    }
    input.addEventListener("focus", function () { loadIndex().catch(function () {}); if (input.value.trim()) run(); });
    input.addEventListener("input", run);
    input.addEventListener("keydown", function (e) {
      if (e.key === "ArrowDown" && items.length) { e.preventDefault(); setActive((active + 1) % items.length); }
      else if (e.key === "ArrowUp" && items.length) { e.preventDefault(); setActive((active - 1 + items.length) % items.length); }
      else if (e.key === "Enter") {
        var target = items[active >= 0 ? active : 0];
        if (target) { e.preventDefault(); window.location.href = target.getAttribute("href"); close(); }
      } else if (e.key === "Escape") { if (!panel.hidden) { close(); } else { input.value = ""; input.blur(); } }
    });
    document.addEventListener("click", function (e) { if (!root.contains(e.target)) close(); });
    document.addEventListener("keydown", function (e) {
      var tag = (document.activeElement && document.activeElement.tagName) || "";
      if (e.key === "/" && !/INPUT|TEXTAREA|SELECT/.test(tag) && !e.metaKey && !e.ctrlKey && !e.altKey) {
        e.preventDefault(); input.focus(); input.select();
      }
    });
    // Support ?q= links (for example from the landing page).
    var m = /[?&]q=([^&]+)/.exec(window.location.search);
    if (m) { input.value = decodeURIComponent(m[1].replace(/\+/g, " ")); input.focus(); run(); }
  }

  /* ---------------------------------------------------------------- scrollable diagrams */
  // On narrow screens wide diagrams scroll sideways; make them reachable by keyboard.
  function initDiagrams() {
    function update() {
      document.querySelectorAll(".diagram").forEach(function (d) {
        var scrolls = d.scrollWidth > d.clientWidth + 1;
        if (scrolls) {
          d.setAttribute("tabindex", "0");
          d.setAttribute("role", "region");
          var cap = d.querySelector("figcaption");
          d.setAttribute("aria-label", (cap ? cap.textContent : "Diagram") + " (scrollable)");
        } else if (d.getAttribute("role") === "region") {
          d.removeAttribute("tabindex"); d.removeAttribute("role"); d.removeAttribute("aria-label");
        }
      });
    }
    update();
    window.addEventListener("resize", update, { passive: true });
  }

  function init() { initSidebar(); initToc(); initSearch(); initDiagrams(); }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
