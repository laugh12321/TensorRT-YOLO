(function () {
  var KEY = "trtyolo-lang";

  function apply(lang, persist) {
    var en = lang === "en";
    document.documentElement.lang = en ? "en" : "zh-CN";
    if (persist) {
      try { localStorage.setItem(KEY, en ? "en" : "zh"); } catch (e) {}
    }

    var title = document.querySelector("title");
    if (title) {
      var nextTitle = title.getAttribute(en ? "data-en" : "data-zh");
      if (nextTitle) document.title = nextTitle;
    }
    var meta = document.querySelector('meta[name="description"]');
    if (meta) {
      var nextDesc = meta.getAttribute(en ? "data-en" : "data-zh");
      if (nextDesc) meta.setAttribute("content", nextDesc);
    }
    document.querySelectorAll("[data-zh-alt]").forEach(function (el) {
      el.setAttribute("alt", el.getAttribute(en ? "data-en-alt" : "data-zh-alt"));
    });
    document.querySelectorAll("[data-zh-aria]").forEach(function (el) {
      el.setAttribute("aria-label", el.getAttribute(en ? "data-en-aria" : "data-zh-aria"));
    });
    document.querySelectorAll("[data-set-lang]").forEach(function (btn) {
      btn.setAttribute("aria-pressed", btn.getAttribute("data-set-lang") === (en ? "en" : "zh") ? "true" : "false");
    });
    document.dispatchEvent(new CustomEvent("trtyolo:languagechange", { detail: { lang: en ? "en" : "zh" } }));
  }

  document.addEventListener("click", function (e) {
    var btn = e.target.closest("[data-set-lang]");
    if (!btn) return;
    apply(btn.getAttribute("data-set-lang"), true);
  });

  apply(document.documentElement.lang === "en" ? "en" : "zh", false);
})();
