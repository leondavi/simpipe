/* simpipe project site: progressive enhancement only.
   The page is fully readable without JavaScript. */
(function () {
  "use strict";

  var doc = document.documentElement;
  var reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)");

  /* ---------------------------------------------------------------- theme */
  function currentTheme() { return doc.getAttribute("data-theme") === "light" ? "light" : "dark"; }
  function applyTheme(t, persist) {
    doc.setAttribute("data-theme", t);
    var btn = document.querySelector(".theme-toggle");
    if (btn) btn.setAttribute("aria-label", t === "light" ? "Switch to dark theme" : "Switch to light theme");
    if (persist) { try { localStorage.setItem("simpipe-theme", t); } catch (e) {} }
  }
  function initTheme() {
    applyTheme(currentTheme(), false);
    var btn = document.querySelector(".theme-toggle");
    if (btn) btn.addEventListener("click", function () {
      applyTheme(currentTheme() === "light" ? "dark" : "light", true);
    });
    var mq = window.matchMedia("(prefers-color-scheme: light)");
    var onChange = function (e) {
      var stored = null;
      try { stored = localStorage.getItem("simpipe-theme"); } catch (err) {}
      if (!stored) applyTheme(e.matches ? "light" : "dark", false);
    };
    if (mq.addEventListener) mq.addEventListener("change", onChange);
  }

  /* ---------------------------------------------------------------- nav */
  function initNav() {
    var nav = document.querySelector(".nav");
    var menuBtn = document.querySelector(".nav__menu");
    var links = document.getElementById("nav-links");
    var onScroll = function () { nav.classList.toggle("is-scrolled", window.scrollY > 8); };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();

    if (menuBtn && links) {
      var setOpen = function (open) {
        links.classList.toggle("is-open", open);
        menuBtn.setAttribute("aria-expanded", String(open));
        menuBtn.setAttribute("aria-label", open ? "Close menu" : "Open menu");
      };
      menuBtn.addEventListener("click", function () { setOpen(!links.classList.contains("is-open")); });
      links.addEventListener("click", function (e) { if (e.target.closest("a")) setOpen(false); });
      document.addEventListener("keydown", function (e) {
        if (e.key === "Escape" && links.classList.contains("is-open")) { setOpen(false); menuBtn.focus(); }
      });
    }

    if (!("IntersectionObserver" in window) || !links) return;
    var map = {};
    links.querySelectorAll('a[href^="#"]').forEach(function (a) { map[a.getAttribute("href").slice(1)] = a; });
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        var a = map[en.target.id];
        if (!a) return;
        if (en.isIntersecting) {
          Object.keys(map).forEach(function (k) { map[k].classList.remove("is-active"); map[k].removeAttribute("aria-current"); });
          a.classList.add("is-active");
          a.setAttribute("aria-current", "true");
        }
      });
    }, { rootMargin: "-45% 0px -50% 0px" });
    Object.keys(map).forEach(function (id) { var el = document.getElementById(id); if (el) io.observe(el); });
  }

  /* ---------------------------------------------------------------- pipeline ribbon */
  // Konata-style staircase: each row is one micro-op; segments are pipeline stages
  // (fetch, decode, issue, execute, wait, commit). The pattern repeats every K rows
  // so the diagonal scroll loops seamlessly.
  var PATTERNS = [
    [2, 1, 1, 1, 0, 1], [2, 1, 2, 3, 0, 1], [1, 1, 1, 1, 2, 1], [2, 1, 3, 4, 0, 1],
    [1, 1, 1, 2, 1, 1], [2, 1, 1, 1, 3, 1], [1, 1, 2, 6, 0, 1], [2, 1, 1, 1, 1, 1]
  ];
  var STAGES = ["s-f", "s-d", "s-i", "s-x", "s-w", "s-c"];
  function buildTrack(host, side, height, cell, pitch) {
    var K = PATTERNS.length;
    var track = document.createElement("div");
    track.className = "ribbon__track ribbon__track--" + side;
    var rows = Math.ceil(height / pitch) + K + 2;
    track.style.width = (rows * cell + 260) + "px";
    track.style.height = (rows * pitch) + "px";
    track.style.setProperty("--rx", -(K * cell) + "px");
    track.style.setProperty("--ry", -(K * pitch) + "px");
    if (side === "r") track.style.left = Math.round((host.offsetWidth || 1440) * 0.7) + "px";
    for (var i = 0; i < rows; i++) {
      var row = document.createElement("div");
      row.className = "ribbon__row";
      row.style.top = (i * pitch) + "px";
      row.style.left = (i * cell) + "px";
      var p = PATTERNS[i % K];
      for (var s = 0; s < STAGES.length; s++) {
        if (!p[s]) continue;
        var seg = document.createElement("i");
        seg.className = STAGES[s];
        seg.style.width = (p[s] * cell - 2) + "px";
        row.appendChild(seg);
      }
      track.appendChild(row);
    }
    return track;
  }
  function initRibbon() {
    var host = document.querySelector("[data-pipeline-ribbon]");
    if (!host) return;
    var h = host.offsetHeight || 620;
    host.appendChild(buildTrack(host, "l", h, 16, 20));
    host.appendChild(buildTrack(host, "r", h, 16, 20));
  }

  /* ---------------------------------------------------------------- copy buttons */
  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) return navigator.clipboard.writeText(text);
    return new Promise(function (resolve, reject) {
      var ta = document.createElement("textarea");
      ta.value = text; ta.setAttribute("readonly", ""); ta.style.position = "fixed"; ta.style.opacity = "0";
      document.body.appendChild(ta); ta.select();
      try { document.execCommand("copy") ? resolve() : reject(); } catch (e) { reject(e); }
      document.body.removeChild(ta);
    });
  }
  function initCopy() {
    document.querySelectorAll(".copy-btn").forEach(function (btn) {
      var label = btn.querySelector(".copy-btn__label");
      var original = label ? label.textContent : "";
      var use = btn.querySelector("use");
      btn.addEventListener("click", function () {
        var text = btn.getAttribute("data-copy-text");
        if (!text) {
          var block = btn.closest(".code");
          var pre = block && block.querySelector("pre");
          text = pre ? pre.textContent : "";
        }
        copyText(text.replace(/\s+$/, "") + "\n").then(function () {
          btn.classList.add("is-copied");
          if (label) label.textContent = "Copied";
          if (use) use.setAttribute("href", "#i-check");
          setTimeout(function () {
            btn.classList.remove("is-copied");
            if (label) label.textContent = original;
            if (use) use.setAttribute("href", "#i-copy");
          }, 1800);
        }, function () {
          // Clipboard unavailable (e.g. file:// preview): select the text instead.
          var block = btn.closest(".code") || btn.closest(".term");
          var pre = block && block.querySelector("pre");
          if (pre && window.getSelection) {
            var range = document.createRange();
            range.selectNodeContents(pre);
            var sel = window.getSelection(); sel.removeAllRanges(); sel.addRange(range);
          }
          if (label) label.textContent = "Press Ctrl+C";
        });
      });
    });
  }

  /* ---------------------------------------------------------------- tabs (get started) */
  function initTabs() {
    document.querySelectorAll("[data-tabs]").forEach(function (root) {
      var tabs = Array.prototype.slice.call(root.querySelectorAll('[role="tab"]'));
      function select(tab, focus) {
        tabs.forEach(function (t) {
          var on = t === tab;
          t.setAttribute("aria-selected", String(on));
          t.tabIndex = on ? 0 : -1;
          var panel = document.getElementById(t.getAttribute("aria-controls"));
          if (panel) panel.hidden = !on;
        });
        if (focus) tab.focus();
      }
      tabs.forEach(function (t, i) {
        t.addEventListener("click", function () { select(t, false); });
        t.addEventListener("keydown", function (e) {
          var n = null;
          if (e.key === "ArrowRight") n = tabs[(i + 1) % tabs.length];
          else if (e.key === "ArrowLeft") n = tabs[(i - 1 + tabs.length) % tabs.length];
          else if (e.key === "Home") n = tabs[0];
          else if (e.key === "End") n = tabs[tabs.length - 1];
          if (n) { e.preventDefault(); select(n, true); }
        });
      });
      // Panels are all visible without JavaScript; show only the selected one.
      var initial = tabs.filter(function (t) { return t.getAttribute("aria-selected") === "true"; })[0] || tabs[0];
      if (initial) select(initial, false);
    });
    // Highlight the installer for the visitor's system.
    var ua = (navigator.userAgentData && navigator.userAgentData.platform) || navigator.platform || navigator.userAgent || "";
    var os = /mac/i.test(ua) ? "mac" : /^win|windows/i.test(ua) ? "windows" : /linux|x11/i.test(ua) && !/android/i.test(navigator.userAgent) ? "linux" : "";
    if (os) {
      document.querySelectorAll('.dl-card[data-os="' + os + '"]').forEach(function (card) {
        card.classList.add("dl-card--match");
        var badge = card.querySelector(".dl-card__badge");
        if (badge) badge.hidden = false;
      });
    }
    // Links such as the hero's Download button open a given tab.
    document.querySelectorAll("[data-open-tab]").forEach(function (a) {
      a.addEventListener("click", function () {
        var tab = document.getElementById(a.getAttribute("data-open-tab"));
        if (tab) tab.click();
      });
    });
  }

  /* ---------------------------------------------------------------- screenshot tour + lightbox */
  function initTour() {
    var root = document.querySelector("[data-tour]");
    if (!root) return;
    var tabs = Array.prototype.slice.call(root.querySelectorAll('[role="tab"]'));
    var img = root.querySelector(".tour__img");
    var capText = root.querySelector(".tour__caption-text");
    var count = root.querySelector(".tour__count");
    var expand = root.querySelector(".tour__expand");
    var current = 0;

    function captionFor(t) {
      return t.querySelector(".tour__name").textContent + ": " + t.querySelector(".tour__desc").textContent;
    }
    function preload(i) {
      var t = tabs[(i + tabs.length) % tabs.length];
      var im = new Image(); im.src = t.getAttribute("data-src");
    }
    function select(i, focus) {
      current = (i + tabs.length) % tabs.length;
      var t = tabs[current];
      tabs.forEach(function (x) {
        var on = x === t;
        x.setAttribute("aria-selected", String(on));
        x.tabIndex = on ? 0 : -1;
      });
      var src = t.getAttribute("data-src");
      if (img.getAttribute("src") !== src) {
        img.classList.add("is-loading");
        img.onload = function () { img.classList.remove("is-loading"); };
        img.onerror = function () { img.classList.remove("is-loading"); };
        img.src = src;
      }
      img.alt = t.getAttribute("data-alt");
      capText.textContent = captionFor(t);
      count.textContent = (current + 1) + " / " + tabs.length;
      if (focus) {
        t.focus();
        t.scrollIntoView({ block: "nearest", inline: "nearest" });
      }
      preload(current + 1);
    }
    tabs.forEach(function (t, i) {
      t.addEventListener("click", function () { select(i, false); });
      t.addEventListener("keydown", function (e) {
        var d = 0;
        if (e.key === "ArrowDown" || e.key === "ArrowRight") d = 1;
        else if (e.key === "ArrowUp" || e.key === "ArrowLeft") d = -1;
        else if (e.key === "Home") { e.preventDefault(); select(0, true); return; }
        else if (e.key === "End") { e.preventDefault(); select(tabs.length - 1, true); return; }
        if (d) { e.preventDefault(); select(i + d, true); }
      });
    });
    tabs.forEach(function (t, i) { t.tabIndex = i === 0 ? 0 : -1; });

    var dlg = document.querySelector(".lightbox");
    if (!dlg || typeof dlg.showModal !== "function") {
      if (expand) expand.hidden = true;
      return;
    }
    var lbImg = dlg.querySelector(".lightbox__img");
    var lbCap = dlg.querySelector(".lightbox__cap");
    var opener = null;
    function show(i) {
      select(i, false);
      var t = tabs[current];
      lbImg.src = t.getAttribute("data-src");
      lbImg.alt = t.getAttribute("data-alt");
      lbCap.textContent = (current + 1) + " / " + tabs.length + "  \u2014  " + captionFor(t);
    }
    function open() {
      opener = document.activeElement;
      show(current);
      dlg.showModal();
      document.body.style.overflow = "hidden";
    }
    dlg.addEventListener("close", function () {
      document.body.style.overflow = "";
      if (opener && opener.focus) opener.focus();
    });
    if (expand) expand.addEventListener("click", open);
    img.addEventListener("click", open);
    dlg.querySelector(".lightbox__prev").addEventListener("click", function () { show(current - 1); });
    dlg.querySelector(".lightbox__next").addEventListener("click", function () { show(current + 1); });
    dlg.querySelector(".lightbox__close").addEventListener("click", function () { dlg.close(); });
    dlg.addEventListener("click", function (e) { if (e.target === dlg || e.target.classList.contains("lightbox__inner")) dlg.close(); });
    dlg.addEventListener("keydown", function (e) {
      if (e.key === "ArrowRight") { e.preventDefault(); show(current + 1); }
      else if (e.key === "ArrowLeft") { e.preventDefault(); show(current - 1); }
    });
  }

  /* ---------------------------------------------------------------- demo video */
  // The video files are produced separately. If neither source can be loaded, the
  // poster stays visible, native controls are removed and a short notice is shown.
  function initVideo() {
    var figs = document.querySelectorAll("[data-video]");
    var videos = [];
    for (var i = 0; i < figs.length; i++) initVideoFigure(figs[i], videos);
  }
  function initVideoFigure(fig, videos) {
    var video = fig.querySelector("video");
    videos.push(video);
    // Only one video plays at a time.
    video.addEventListener("play", function () {
      videos.forEach(function (v) { if (v !== video && !v.paused) v.pause(); });
    });
    var frame = fig.querySelector(".video__frame");
    var pending = fig.querySelector(".video__pending");
    var sources = video.querySelectorAll("source");
    var missing = false;

    var play = document.createElement("button");
    play.type = "button";
    play.className = "video__play";
    play.setAttribute("aria-label", fig.getAttribute("data-video-label") || "Play the demo video");
    play.innerHTML = '<svg class="icon" aria-hidden="true"><use href="#i-play"/></svg>';
    frame.appendChild(play);
    play.addEventListener("click", function () {
      var p = video.play();
      if (p && p.catch) p.catch(function () {});
    });
    // Hide the overlay while the video plays; bring it back when paused or ended.
    function setOverlay(show) {
      play.hidden = !show;
      fig.classList.toggle("is-playing", !show);
    }
    video.addEventListener("play", function () { setOverlay(false); });
    video.addEventListener("playing", function () { setOverlay(false); });
    video.addEventListener("pause", function () { if (!video.seeking) setOverlay(true); });
    video.addEventListener("ended", function () { setOverlay(true); });

    function markMissing() {
      if (missing) return;
      missing = true;
      fig.classList.add("is-missing");
      video.removeAttribute("controls");
      video.setAttribute("aria-hidden", "true");
      video.tabIndex = -1;
      play.remove();
      if (pending) pending.hidden = false;
    }
    if (sources.length) sources[sources.length - 1].addEventListener("error", markMissing);
    video.addEventListener("error", markMissing);
    // The error may have fired before this deferred script ran.
    if (video.networkState === 3 /* NETWORK_NO_SOURCE */) markMissing();
  }

  /* ---------------------------------------------------------------- the film: hero card + player */
  // The hero card plays a short silent loop once the page has loaded and the card is on
  // screen. Clicking it (or any [data-film-open] link) opens the film in a modal player;
  // the film itself is fetched only then. Without JavaScript the links lead to the MP4.
  function initFilm() {
    var dlg = document.getElementById("film-player");
    var card = document.querySelector(".film__card");
    var loop = document.querySelector(".film__loop");
    var isOpen = false;
    var loopWanted = false;

    function playLoop() {
      if (!loop || !loopWanted || isOpen) return;
      var p = loop.play();
      if (p && p.catch) p.catch(function () {});
    }
    (function initLoop() {
      var conn = navigator.connection;
      if (!loop || !card || reduceMotion.matches || (conn && conn.saveData) || !("IntersectionObserver" in window)) return;
      loop.muted = true;
      loop.addEventListener("playing", function () { loop.classList.add("is-playing"); });
      var started = false;
      function watch() {
        new IntersectionObserver(function (entries) {
          loopWanted = entries[0].isIntersecting;
          if (loopWanted && !started) {
            started = true;
            loop.preload = "auto";
            loop.src = loop.getAttribute("data-src");
          }
          if (loopWanted) playLoop(); else if (started) loop.pause();
        }, { threshold: 0.15 }).observe(card);
      }
      if (document.readyState === "complete") watch();
      else window.addEventListener("load", watch);
      document.addEventListener("visibilitychange", function () {
        if (document.hidden) loop.pause(); else playLoop();
      });
    })();

    if (!dlg || typeof dlg.showModal !== "function") return;
    var video = dlg.querySelector(".player__video");
    var closeBtn = dlg.querySelector(".player__close");
    var opener = null;

    function source() {
      var conn = navigator.connection;
      var slow = conn && (conn.saveData || /(^|-)2g$/.test(conn.effectiveType || ""));
      var narrow = window.matchMedia("(max-width: 900px)").matches;
      return video.getAttribute(narrow || slow ? "data-src-sd" : "data-src-hd");
    }
    function open(e) {
      if (e) e.preventDefault();
      if (isOpen) return;
      opener = document.activeElement;
      if (!video.getAttribute("src")) { video.preload = "auto"; video.src = source(); }
      isOpen = true;
      if (loop) loop.pause();
      dlg.showModal();
      document.body.style.overflow = "hidden";
      closeBtn.focus();
      try { video.currentTime = 0; } catch (err) {}
      video.muted = false;
      var p = video.play();
      if (p && p.catch) p.catch(function () {});
    }
    function close() { if (dlg.open) dlg.close(); }
    dlg.addEventListener("close", function () {
      isOpen = false;
      video.pause();
      document.body.style.overflow = "";
      if (opener && opener.focus) { try { opener.focus({ preventScroll: true }); } catch (err) { opener.focus(); } }
      playLoop();
    });
    closeBtn.addEventListener("click", close);
    // A click on the dimmed backdrop (outside the video and its caption) closes the player.
    dlg.addEventListener("click", function (e) {
      if (e.target === dlg || e.target.classList.contains("player__inner")) close();
    });
    // Keep keyboard focus inside the player.
    dlg.addEventListener("keydown", function (e) {
      if (e.key !== "Tab") return;
      var items = [closeBtn, video];
      var i = items.indexOf(document.activeElement);
      if (e.shiftKey && i <= 0) { e.preventDefault(); items[items.length - 1].focus(); }
      else if (!e.shiftKey && (i === items.length - 1 || i === -1)) { e.preventDefault(); items[0].focus(); }
    });
    document.querySelectorAll("[data-film-open]").forEach(function (a) { a.addEventListener("click", open); });
    // Pause the other videos on the page while the film plays.
    video.addEventListener("play", function () {
      document.querySelectorAll("video").forEach(function (v) { if (v !== video && v !== loop && !v.paused) v.pause(); });
    });
  }

  /* ---------------------------------------------------------------- reveal on scroll */
  function initReveal() {
    if (reduceMotion.matches || !("IntersectionObserver" in window)) return;
    var els = document.querySelectorAll(".section__head, .feature, .level, .teach__card, .limits li, .next__card, .table-wrap, .arch, .tour, .tabs, .cite > *, .video, .term, .v7__builder > *, .figview, .cost");
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (en) {
        if (en.isIntersecting) { en.target.classList.add("is-visible"); io.unobserve(en.target); }
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.05 });
    els.forEach(function (el) {
      var r = el.getBoundingClientRect();
      if (r.top < window.innerHeight) return; // already on screen: never hide it
      el.classList.add("reveal");
      io.observe(el);
    });
  }

  function init() {
    initTheme();
    initNav();
    initRibbon();
    initCopy();
    initTabs();
    initTour();
    initVideo();
    initFilm();
    initReveal();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
