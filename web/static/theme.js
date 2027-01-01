// Apply the saved palette before the first paint, independently of chat startup.
(() => {
  const key = "minigpt.theme";
  const root = document.documentElement;
  function apply(value) {
    root.dataset.theme = value === "light" || value === "dark" ? value : "system";
  }

  try {
    apply(localStorage.getItem(key));
  } catch {
    apply("system");
  }

  document.addEventListener("DOMContentLoaded", () => {
    const picker = document.getElementById("theme");
    const toggle = document.getElementById("theme-toggle");
    const container = toggle.parentElement;

    function render() {
      for (const button of picker.children) {
        const selected = button.value === root.dataset.theme;
        button.setAttribute("aria-pressed", selected);
        if (selected) {
          toggle.replaceChildren(button.firstElementChild.cloneNode(true));
          toggle.title = "Theme · " + button.title;
          toggle.setAttribute("aria-label", toggle.title);
        }
      }
    }

    function openMenu(open) {
      picker.hidden = !open;
      toggle.setAttribute("aria-expanded", open);
    }

    render();
    toggle.onclick = () => openMenu(picker.hidden);
    for (const button of picker.children) {
      button.onclick = () => {
        apply(button.value);
        render();
        openMenu(false);
        toggle.focus();
        try {
          localStorage.setItem(key, button.value);
        } catch {
          // The selection still applies to this page if storage is blocked.
        }
      };
    }
    document.addEventListener("pointerdown", event => {
      if (!container.contains(event.target)) openMenu(false);
    });
    document.addEventListener("focusin", event => {
      if (!container.contains(event.target)) openMenu(false);
    });
    document.addEventListener("keydown", event => {
      if (event.key === "Escape" && !picker.hidden) {
        openMenu(false);
        toggle.focus();
      }
    });
    window.addEventListener("storage", event => {
      if (event.key !== key && event.key !== null) return;
      apply(event.newValue);
      render();
    });
  });
})();
