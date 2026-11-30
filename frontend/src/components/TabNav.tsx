import { TABS, useAppStore, type TabId } from "../store/useAppStore";

export const tabId = (id: TabId) => `tab-${id}`;
export const panelId = (id: TabId) => `panel-${id}`;

/** WAI-ARIA tabs: roving tabindex, Left/Right/Home/End keys. */
export function TabNav() {
  const { activeTab, setActiveTab } = useAppStore();
  const move = (to: number, list: HTMLElement | null) => {
    const next = TABS[(to + TABS.length) % TABS.length]!;
    setActiveTab(next.id);
    (list?.children[TABS.indexOf(next)] as HTMLElement | undefined)?.focus();
  };
  return (
    <nav className="border-b border-neutral-200 bg-white" aria-label="Sections">
      <div role="tablist" className="mx-auto flex max-w-screen-2xl gap-1 overflow-x-auto overflow-y-hidden px-6">
        {TABS.map((t, i) => {
          const selected = t.id === activeTab;
          return (
            <button
              key={t.id}
              id={tabId(t.id)}
              type="button"
              role="tab"
              aria-selected={selected}
              aria-controls={panelId(t.id)}
              tabIndex={selected ? 0 : -1}
              onClick={() => setActiveTab(t.id)}
              onKeyDown={(e) => {
                const list = e.currentTarget.parentElement;
                if (e.key === "ArrowRight") move(i + 1, list);
                else if (e.key === "ArrowLeft") move(i - 1, list);
                else if (e.key === "Home") move(0, list);
                else if (e.key === "End") move(TABS.length - 1, list);
                else return;
                e.preventDefault();
              }}
              className={
                "-mb-px flex items-center gap-2 whitespace-nowrap border-b-2 px-4 py-3 text-sm font-medium transition-colors " +
                (selected
                  ? "border-accent-600 text-neutral-900"
                  : "border-transparent text-neutral-500 hover:border-neutral-300 hover:text-neutral-800")
              }
            >
              <span className={"text-xs tabular-nums " + (selected ? "text-accent-600" : "text-neutral-400")}>{i + 1}</span>
              {t.label}
            </button>
          );
        })}
      </div>
    </nav>
  );
}
