const root = new URL("./", import.meta.url);
const storageKey = `nexus-browse:${root.pathname}`;
const filters = ["category", "dimension"];
const dimensions = new Set(["2d", "3d"]);
const dimensionLabel = ({ dimension }) => dimension.toUpperCase();
const sceneLabel = example => `${example.title} · ${dimensionLabel(example)}`;
const sceneHref = example => new URL(`${example.slug}/`, root);
const byId = id => document.getElementById(id);

function readCatalog(page) {
    const groups = Array.from(page.querySelectorAll("#example-groups [data-category]"), section => {
        const category = section.dataset.category;
        const name = section.querySelector("h3").textContent;
        const entries = Array.from(section.querySelectorAll("a[data-scene-link]"), link => ({
            slug: link.dataset.sceneLink,
            dimension: link.dataset.dimension,
            category,
            categoryName: name,
            title: link.querySelector(".card-title").textContent,
            description: link.querySelector(".card-description").textContent,
            link,
        }));
        return { category, name, section, entries };
    });
    return { groups, examples: groups.flatMap(group => group.entries) };
}

function element(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text) node.textContent = text;
    return node;
}

function browseState(address, groups) {
    const q = address.searchParams.get("q") ?? "";
    const category = address.searchParams.get("category");
    const dimension = address.searchParams.get("dimension");
    return {
        q,
        category: groups.some(group => group.category === category) ? category : "all",
        dimension: dimensions.has(dimension) ? dimension : "all",
    };
}

function browseUrl(state, address = new URL(root)) {
    for (const key of ["q", ...filters]) {
        const value = state[key];
        if (value && (key === "q" || value !== "all")) address.searchParams.set(key, value);
        else address.searchParams.delete(key);
    }
    return address;
}

function recalledBrowse() {
    try {
        const saved = JSON.parse(sessionStorage.getItem(storageKey));
        return typeof saved?.state?.q === "string" && Number.isFinite(saved.top) ? saved : null;
    } catch {
        return null;
    }
}

function matches(example, state) {
    if (state.category !== "all" && example.category !== state.category) return false;
    if (state.dimension !== "all" && example.dimension !== state.dimension) return false;
    const words = state.q.toLowerCase().trim().split(/\s+/);
    const text = [example.slug.replaceAll("-", " "), example.title, example.description,
        example.dimension, example.categoryName, example.category].join(" ").toLowerCase();
    return words.every(word => text.includes(word));
}

function catalog({ groups, examples }) {
    const search = byId("example-search");
    const count = byId("example-count");
    const empty = byId("catalog-empty");
    const buttons = Array.from(document.querySelectorAll("[data-filter]"));
    const cards = new Map(examples.map(example => [example.slug, example.link.closest("li")]));
    let state = browseState(new URL(location.href), groups);
    let focusScene = null;
    const saved = recalledBrowse();
    const isReturning = location.hash === "#examples" && saved
        && ["q", ...filters].every(key => state[key] === saved.state[key]);
    const restore = history.state?.nexusBrowse ?? (isReturning ? saved : null);

    function render() {
        if (search.value !== state.q) search.value = state.q;
        const visible = new Set();
        const nonempty = new Set();
        for (const example of examples) {
            const show = matches(example, state);
            cards.get(example.slug).hidden = !show;
            if (show) {
                visible.add(example.slug);
                nonempty.add(example.category);
            }
        }
        for (const { category, section } of groups) section.hidden = !nonempty.has(category);
        for (const button of buttons) {
            button.setAttribute("aria-pressed", String(state[button.dataset.filter] === button.value));
        }
        const message = `${visible.size} ${visible.size === 1 ? "example" : "examples"}`;
        if (count.textContent !== message) count.textContent = message;
        empty.hidden = visible.size !== 0;
    }

    function save(updateUrl = false) {
        const browse = { state, top: scrollY, focusScene };
        try {
            const address = updateUrl ? browseUrl(state, new URL(location.href)) : location.href;
            history.replaceState({ ...history.state, nexusBrowse: browse }, "", address);
        } catch {
            // history can be unavailable while the document is deactivating.
        }
        try {
            sessionStorage.setItem(storageKey, JSON.stringify(browse));
        } catch {
            // Browsing and ordinary URL history still work with storage disabled.
        }
    }

    search.addEventListener("input", () => {
        state = { ...state, q: search.value };
        focusScene = null;
        render();
        save(true);
    });
    for (const button of buttons) {
        button.addEventListener("click", () => {
            state = { ...state, [button.dataset.filter]: button.value };
            focusScene = null;
            render();
            save(true);
        });
    }
    byId("reset-filters").addEventListener("click", () => {
        state = { q: "", category: "all", dimension: "all" };
        focusScene = null;
        render();
        save(true);
        search.focus();
    });
    document.addEventListener("click", event => {
        const link = event.target.closest("[data-scene-link]");
        if (!link) return;
        focusScene = link.dataset.sceneLink;
        save();
    });
    window.addEventListener("pagehide", () => save());
    window.addEventListener("popstate", () => {
        state = browseState(new URL(location.href), groups);
        render();
    });
    render();
    if (restore) {
        focusScene = restore.focusScene ?? null;
        requestAnimationFrame(() => {
            window.scrollTo({ top: restore.top, behavior: "instant" });
            const item = cards.get(focusScene);
            if (item && !item.hidden) item.querySelector("a").focus({ preventScroll: true });
        });
    }
}

function player(current, { groups: catalogGroups, examples }) {
    const saved = recalledBrowse();
    const returnLink = byId("catalog-link");
    if (saved) {
        const address = browseUrl(saved.state);
        address.hash = "examples";
        returnLink.href = address;
    }
    byId("name").textContent = current.title;
    byId("name").dataset.catalogTitle = "true";
    document.title = `Nexus · ${sceneLabel(current)}`;
    byId("scene-dimension").textContent = dimensionLabel(current);
    byId("scene-category").textContent = current.categoryName;
    byId("scene-labels").hidden = false;
    byId("scene-description").textContent = current.description;
    byId("scene-description").hidden = false;
    byId("orbit-control").hidden = current.dimension === "2d";
    byId("grab-help").hidden = false;
    byId("grab-action").textContent = current.category === "mpm"
        ? "pushes particles or grabs a body" : "grabs a body";
    byId("player-navigation").hidden = false;

    const picker = byId("scene-picker");
    picker.hidden = false;
    const toggle = picker.querySelector("summary");
    const search = byId("picker-search");
    const results = byId("picker-results");
    const empty = byId("picker-empty");
    const groups = new Map();
    const links = new Map();
    for (const { category, name, entries } of catalogGroups) {
        const group = element("section");
        group.append(element("h2", null, name));
        for (const example of entries) {
            const link = element("a", null, example.title);
            link.href = sceneHref(example);
            link.append(element("span", "dimension", dimensionLabel(example)));
            if (example === current) link.setAttribute("aria-current", "page");
            group.append(link);
            links.set(example.slug, link);
        }
        groups.set(category, group);
        results.append(group);
    }

    function filterPicker() {
        const activeGroups = new Set();
        for (const example of examples) {
            const show = matches(example, { q: search.value, category: "all", dimension: "all" });
            links.get(example.slug).hidden = !show;
            if (show) activeGroups.add(example.category);
        }
        for (const [category, group] of groups) group.hidden = !activeGroups.has(category);
        empty.hidden = activeGroups.size > 0;
    }

    picker.addEventListener("toggle", () => {
        if (picker.open) search.focus();
    });
    search.addEventListener("input", filterPicker);
    picker.addEventListener("keydown", event => {
        if (event.key === "Escape" && picker.open) {
            event.preventDefault();
            picker.open = false;
            toggle.focus();
        } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
            const visible = Array.from(links.values()).filter(link => !link.hidden);
            if (visible.length === 0) return;
            event.preventDefault();
            const index = visible.indexOf(document.activeElement);
            const next = event.key === "ArrowDown" ? (index + 1) % visible.length :
                (index <= 0 ? visible.length - 1 : index - 1);
            visible[next].focus();
        }
    });
    document.addEventListener("pointerdown", event => {
        if (picker.open && !picker.contains(event.target)) picker.open = false;
    });

    const filtered = saved ? examples.filter(example => matches(example, saved.state)) : examples;
    const nearby = filtered.includes(current) && filtered.length > 1 ? filtered : examples;
    const index = nearby.indexOf(current);
    for (const [id, neighbor] of [["previous-scene", nearby[index - 1]], ["next-scene", nearby[index + 1]]]) {
        if (!neighbor) continue;
        const link = byId(id);
        link.href = sceneHref(neighbor);
        link.querySelector("strong").textContent = sceneLabel(neighbor);
        link.hidden = false;
    }
    byId("nearby-scenes").hidden = false;
}

if (document.body.dataset.galleryPage === "catalog") {
    catalog(readCatalog(document));
} else if (document.documentElement.dataset.scene) {
    try {
        const response = await fetch(root);
        if (!response.ok) throw new Error(`Catalog HTTP ${response.status}`);
        // Template content stays inert so opening a simulation does not fetch
        // the catalog's previews or execute the catalog script.
        const source = document.createElement("template");
        source.innerHTML = await response.text();
        const data = readCatalog(source.content);
        const current = data.examples.find(example => example.slug === document.documentElement.dataset.scene);
        if (current) player(current, data);
    } catch {
        // The direct player and the static link to All examples remain usable.
    }
}
