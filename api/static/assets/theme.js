(() => {
  const THEMES = new Set(["dark", "light", "monokai", "darcula"]);
  const STORAGE_KEY = "igs-ui-theme";

  function normalizeTheme(raw) {
    const value = String(raw || "").trim().toLowerCase();
    return THEMES.has(value) ? value : "dark";
  }

  function faviconPath(theme) {
    return `/assets/static/favicon-${normalizeTheme(theme)}.svg`;
  }

  function applyTheme(raw) {
    const theme = normalizeTheme(raw);
    document.documentElement.setAttribute("data-theme", theme);
    try {
      localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      /* ignore */
    }
    const icon = document.getElementById("app-favicon");
    if (icon) {
      icon.setAttribute("href", faviconPath(theme));
    }
    return theme;
  }

  function bootTheme() {
    let stored = "";
    try {
      stored = localStorage.getItem(STORAGE_KEY) || "";
    } catch {
      stored = "";
    }
    return applyTheme(stored || document.documentElement.getAttribute("data-theme"));
  }

  window.applyUiTheme = applyTheme;
  window.normalizeUiTheme = normalizeTheme;
  window.uiThemeFaviconPath = faviconPath;
  bootTheme();
})();
