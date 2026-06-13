export function applyTheme(theme) {
    const root = document.documentElement;

    if (theme === 'dark') {
        root.classList.add('dark');
    } else {
        root.classList.remove('dark');
    }

    localStorage.setItem('theme', theme);
}

export function getInitialTheme() {
    return localStorage.getItem('theme') || 'light';
}

export function initTheme() {
    const theme = getInitialTheme();
    applyTheme(theme);
    return theme;
}