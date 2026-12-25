/* Light or dark, settled before the first paint.
 *
 * "auto" follows Home Assistant when the page is embedded there, because its
 * theme is often set apart from the device's. Opened on its own, the page
 * follows the device.
 */

const THEME = (() => {
    const KEY = "murdock_theme";
    const device = window.matchMedia("(prefers-color-scheme: light)");

    // The page around this one, if it is ours to look at.
    let around = null;
    try {
        if (window.parent !== window) around = window.parent.document.documentElement;
    } catch { /* embedded in another site */ }

    function isLight() {
        const color = around
            && getComputedStyle(around).getPropertyValue("--primary-background-color").trim();
        if (!color) return device.matches;
        // Painted once, any way of writing a colour becomes red, green, blue.
        const dot = document.createElement("canvas").getContext("2d");
        dot.fillStyle = color;
        dot.fillRect(0, 0, 1, 1);
        const [red, green, blue] = dot.getImageData(0, 0, 1, 1).data;
        return 0.299 * red + 0.587 * green + 0.114 * blue > 127;
    }

    function preference() {
        return localStorage.getItem(KEY) || "auto";
    }

    function apply() {
        const chosen = preference();
        document.documentElement.dataset.theme =
            chosen === "auto" ? (isLight() ? "light" : "dark") : chosen;
    }

    function set(chosen) {
        localStorage.setItem(KEY, chosen);
        apply();
    }

    apply();
    device.addEventListener("change", apply);
    if (around) {
        // Home Assistant writes its theme into the style of <html>.
        const watcher = new MutationObserver(apply);
        window.addEventListener("pageshow", () => {
            apply();
            watcher.observe(around, { attributes: true, attributeFilter: ["style"] });
        });
        window.addEventListener("pagehide", () => watcher.disconnect());
    }

    return { preference, set };
})();
